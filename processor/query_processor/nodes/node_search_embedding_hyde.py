# processor/query_processor/nodes/node_search_embedding_hyde.py
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.search_embedding_hyde import HYDE_PROMPT
from processor.query_processor.state import QueryGraphState
from processor.query_processor.logger import logger
from utils.bge_embedding import generate_embeddings
from utils.llm_client import get_llm_client
from utils.milvus_client import get_milvus_client
from utils.milvus_search import create_hybrid_search_requests, hybrid_search


class NodeSearchEmbeddingHyde(NodeBase):

    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState):

        rewritten_query = state.get("rewritten_query")
        item_names = state.get("item_names")

        try:
            hyde_doc = self._step1_create_hyde_doc(rewritten_query)
            print(hyde_doc)

            res = self._step2_search_embedding_hyde(rewritten_query, hyde_doc, item_names)

            return {
                "hyde_embedding_chunks": res,
                "hyde_doc": hyde_doc
            }

        except Exception as e:
            logger.exception(f"假设性文档向量搜索失败: {e}")
            return {
                "hyde_embedding_chunks": [],
                "hyde_doc": ""
            }


    def _step1_create_hyde_doc(self, rewritten_query: str):
        logger.info("开始生成假设性文档...")

        try:
            llm = get_llm_client(model = "qwen3.7-max")
            hyde_prompt_template = ChatPromptTemplate.from_messages(
                messages = [
                    ("human", HYDE_PROMPT)
                ]
            )

            parser = StrOutputParser()

            chain = hyde_prompt_template | llm | parser

            hyde_doc = chain.invoke({
                "rewritten_query": rewritten_query
            })

            return hyde_doc
        except Exception as e:
            logger.exception(f"生成假设文档失败: {e}")
            raise e


    def _step2_search_embedding_hyde(self, rewritten_query: str, hyde_doc: str, item_names: list):
        try:
            combined_text = rewritten_query + " " + hyde_doc

            embeddings = generate_embeddings([combined_text])
            dense_vector = embeddings["dense"][0]
            sparse_vector = embeddings["sparse"][0]

            collection_name = self.config.chunks_collection

            expr = None
            if item_names:
                expr = f"item_name in {item_names}"
                logger.info(f"过滤条件: {expr}")
            else:
                logger.info("未指定商品名过滤，将全库检索")

            reqs = create_hybrid_search_requests(
                dense_vector = dense_vector,
                sparse_vector = sparse_vector,
                expr = expr,
                limit = 10
            )

            logger.info("开始执行milvus混合检索")

            milvus_client = get_milvus_client()
            res = hybrid_search(
                client = milvus_client,
                collection_name = collection_name,
                reqs = reqs,
                ranker_weights = (0.8, 0.2),
                output_fields = ["chunk_id", "content", "item_name"]
            )

            return res[0] if res else []

        except Exception as e:
            logger.error(f"步骤2: 检索过程发生异常: {e}")
            raise e

if __name__ == "__main__":
    init_state = {
        "rewritten_query": "关于brother HAK180烫金机，如何调节转印温度？",
        "item_names": ["BrotherHAK180扫描仪", "联想LJ2268系列激光打印机"]
    }

    node = NodeSearchEmbeddingHyde()
    state = node.process(init_state)

    print(state)