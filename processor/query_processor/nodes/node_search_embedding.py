# processor/query_processor/nodes/node_search_embedding.py

from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from processor.query_processor.logger import logger
from utils.bge_m3_embedding_http_util import generate_embeddings
from utils.milvus_client import get_milvus_client
from utils.milvus_search import create_hybrid_search_requests, hybrid_search


class NodeSearchEmbedding(NodeBase):

    name: str = "node_search_embedding"

    def process(self, state: QueryGraphState):

        try:
            rewritten_query = state.get("rewritten_query")
            cities = state.get("cities", [])

            embeddings = generate_embeddings([rewritten_query])
            dense_vector = embeddings["dense"][0]
            sparse_vector = embeddings["sparse"][0]

            collection_name = self.config.tourism_chunks_collection

            expr = None
            if cities:
                expr = f"city in {cities}"
                logger.info(f"过滤条件: {expr}")
            else:
                logger.info("未指定城市，将全库检索")

            reqs = create_hybrid_search_requests(
                dense_vector = dense_vector,
                sparse_vector = sparse_vector,
                expr = expr,
                limit = 100
            )

            logger.info("开始执行Milvus混合检索...")

            milvus_client = get_milvus_client()
            res = hybrid_search(
                client = milvus_client,
                collection_name = collection_name,
                reqs = reqs,
                ranker_weights = (0.8, 0.2),
                output_fields = ["chunk_id", "content", "city"],
                limit = 150
            )

            if res and res[0]:
                logger.info(f" {cities} 检索到 {len(res[0])} 条结果")
                # print(res[0])

            # print(res[0])

            return {"embedding_chunks": res[0] if res else []}


        except Exception as e:
            logger.exception(f"向量搜索失败: {e}")
            return {"embedding_chunks": []}

if __name__ == "__main__":
    node = NodeSearchEmbedding()
    init_state = {
        "cities": ["成都", "乌镇"],
        "rewritten_query": "请问成都有哪些推荐的旅游路线和景点？"
    }

    state = node.process(init_state)

    print(state)

