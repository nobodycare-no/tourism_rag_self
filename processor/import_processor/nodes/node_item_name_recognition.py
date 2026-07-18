import json
from pathlib import Path

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from pymilvus import MilvusClient, DataType

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.bge_embedding import generate_embeddings
from utils.llm_client import get_llm_client
from utils.milvus_client import get_milvus_client

ITEM_SYSTEM_PROMPT = "你是一个专业的商品名称识别模型，请根据提供的信息，识别商品名称。"

ITEM_NAME_USER_PROMPT_TEMPLATE = """
请从以下信息中识别出商品名称与型号：
文件名：{file_title}

正文切片（用于辅助识别）：
{context}

要求：
1. 返回内容为字符串形式，最好是带品牌、型号和名称的完整商品名称。比如：苏伯尓5000W大功率电磁炉；
2. 返回结果应该只包含商品名称，不要添加任何解释或其他内容；
3. 如果无法识别商品名称,请返回空字符串。
"""

class NodeItemNameRecognition(BaseNode):

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        # print(self.name)

        file_title, chunks = self._step1_get_inputs(state)

        context = self._step2_build_context(chunks)

        # print(context)

        item_name = self._step3_call_llm(file_title, context)

        print("商品主体名称为:", item_name)

        chunks = self._step4_update_chunks(state, chunks, item_name)

        dense_vector, sparse_vector = self._step5_generate_vectors(item_name)

        print("稠密向量:", dense_vector)
        print("稀疏向量", sparse_vector)

        self._step6_save_to_milvus(state, file_title, item_name, dense_vector, sparse_vector)
        #
        self.logger.info(f"--- 识别完成: {item_name} ---")

        self._step7_backup(chunks, state)
        #
        return {"chunks": chunks, "item_name": item_name}

    def _step1_get_inputs(self, state: ImportGraphState):
        file_title = state.get("file_title")

        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)

        chunks = state.get("chunks")

        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        return file_title, chunks

    def _step2_build_context(self, chunks: list[dict[str, str]]):
        parts: list[str] = []
        total_chars = 0

        k = self.config.item_name_chunk_k
        max_size = self.config.item_name_chunk_size

        for index, chunk in enumerate(chunks[:k], start = 1):

            chunk_title = chunk.get("title").strip()
            chunk_content = chunk.get("content").strip()

            piece = f"切片{index}\n标题:{chunk_title}\n内容: {chunk_content}"
            parts.append(piece)

            total_chars += len(piece)

            if total_chars > max_size:
                self.logger.warning(f"累计字符数{total_chars}已超过限制{max_size}, 停止继续添加切片内容")
                break

        final_context = "\n\n".join(parts).strip()[:max_size]

        return final_context

    def _step3_call_llm(self, file_title: str, context: str):
        if not context:
            return file_title

        try:
            chat_prompt_template = ChatPromptTemplate.from_messages(
                messages = [
                    ("system", ITEM_SYSTEM_PROMPT),
                    ("human", ITEM_NAME_USER_PROMPT_TEMPLATE)
                ]
            )

            chat_prompt = chat_prompt_template.invoke({
                "file_title":file_title,
                "context":context,
            })

            llm = get_llm_client(model = "qwen3.6-flash")

            response = llm.invoke(chat_prompt)
            item_name = response.content

            item_name = item_name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")

            if not item_name:
                # print("大模型未返回任何输出")
                return file_title

            return item_name

        except Exception as e:
            # print("大模型调用异常")
            self.logger.error(f"大模型调用异常: {e}")
            return file_title


    def _step4_update_chunks(self, state: ImportGraphState, chunks: list[dict[str, str]], item_name: str):
        for chunk in chunks:
            chunk["item_name"] = item_name

        state["chunks"] = chunks

        state["item_name"] = item_name

        return chunks

    def _step5_generate_vectors(self, item_name: str):
        if not item_name:
            return None, None

        vectors = generate_embeddings([item_name])

        dense_vector = vectors["dense"][0]
        sparse_vector = vectors["sparse"][0]

        return dense_vector, sparse_vector


    def _step6_save_to_milvus(self, state, file_title, item_name, dense_vector, sparse_vector):
        try:
            milvus_client = get_milvus_client()
            if not milvus_client:
                self.logger.warning("无法获取 Milvus 客户端（连接失败），跳过数据保存")
                return

            collection_name = self.config.item_name_collection
            if not milvus_client.has_collection(collection_name):
                self._create_item_name_collection(collection_name, milvus_client)

                safe_item_name = self._escape_milvus_string(item_name)

                filter_expr = f'item_name=="{safe_item_name}"'

                milvus_client.delete(collection_name = collection_name, filter=filter_expr)

                data = {
                    "file_title": file_title,
                    "item_name": item_name
                }

                if dense_vector is not None:
                    data["dense_vector"] = dense_vector
                if sparse_vector is not None:
                    data["sparse_vector"] = sparse_vector

                milvus_client.insert(collection_name = collection_name, data = [data])

                state["item_name"] = item_name

        except Exception as e:
            self.logger.warning(f"数据存入Milvus失败，原因: {str(e)}", exc_info=True)

    def _create_item_name_collection(self, collection_name: str, milvus_client: MilvusClient):
        def _build_schema():
            schema = (milvus_client.create_schema(auto_id = True, enable_dynamic_field = True)
                      .add_field(field_name = "pk", datatype = DataType.INT64, is_primary = True)
                      .add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length = 100)
                      .add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length = 100)
                      .add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim = 1024)
                      .add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR))

            return schema

        def _build_index():
            index_params = milvus_client.prepare_index_params()

            index_params.add_index(
                field_name = "dense_vector",
                index_name = "dense_vector_index",
                index_type = "IVF_FLAT",
                metric_type = "COSINE",
                params = {"nlist": 128}
            )

            index_params.add_index(
                field_name = "sparse_vector",
                index_name = "sparse_vector_index",
                index_type = "SPARSE_INVERTED_INDEX",
                metric_type = "IP",
                params = {
                    "inverted_index_algo": "DAAT_MAXSCORE",
                    "normalize": True,
                    "quantization": "none"
                }
            )

            return index_params

        milvus_client.create_collection(
            collection_name = collection_name,
            schema = _build_schema(),
            index_params = _build_index()
        )

    def _escape_milvus_string(self, item_name: str):
        safe_item_name = item_name.replace("\\", "\\\\").replace('"', '\\"').replace("'", "\\'")

        return safe_item_name

    def _step7_backup(self, chunks: list[dict[str, str]], state: ImportGraphState):
        backup_path = rf"{state.get('output_dir')}\{state.get('file_title')}\{state.get('file_title')}_chunks_item_name.json"

        try:
            with open(Path(backup_path), "w", encoding="utf-8") as f_json:
                json.dump(
                    chunks,
                    f_json,
                    ensure_ascii=False,
                    indent=2
                )
                self.logger.info(f"步骤6：chunk_item_name结果备份成功，备份文件路径：{backup_path}")
        except Exception as e:
            # 备份失败仅记录日志，不终止主流程
            self.logger.error(f"步骤6：chunk_item_name结果备份失败，错误信息：{str(e)}", exc_info=False)


if __name__ == "__main__":

    setup_logging()
    node = NodeItemNameRecognition()

    json_path = r"D:\260525\phase4_git\knowledge_base\processor\import_processor\outputs\W585\W585_chunks.json"

    with open(json_path, "r", encoding="utf-8") as f:
        chunks_json = f.read()

    chunks_main = json.loads(chunks_json)

    init_state = {
        "chunks": chunks_main,
        "file_title": "W585",
        "output_dir": r"D:\260525\phase4_git\knowledge_base\processor\import_processor\outputs"
    }

    node.process(init_state)
