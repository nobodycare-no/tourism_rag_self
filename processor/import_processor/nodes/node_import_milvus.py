import json
import time
from threading import Lock
from typing import Any

from pymilvus import MilvusClient, DataType

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, MilvusError
from processor.import_processor.state import ImportGraphState
from utils.escape_milvus_string import escape_milvus_string
from utils.milvus_client import get_milvus_client


_collection_prepare_lock = Lock()
_index_ready_timeout = 60
_index_retry_interval = 1


class NodeImportMilvus(BaseNode):

    name = "node_import_milvus"

    def process(self, state: ImportGraphState):
        # print(self.name)

        chunks_json_data, vector_dimension = self._step1_check_input(state)

        client = self._step2_prepare_collection(vector_dimension)

        self._step3_clean_old_data(client, chunks_json_data)

        updated_chunks = self._step4_insert_data(client, chunks_json_data)

        self._step5_backup(state, updated_chunks)

        return {"chunks": updated_chunks}

    def _step1_check_input(self, state: ImportGraphState):
        chunks = state.get("chunks")

        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        if 'dense_vector' not in chunks[0]:
            raise StateFieldError(field_name="chunks", message="错误: 数据中缺失sparse_vector字段")

        vector_dimension = len(chunks[0]['dense_vector'])

        return chunks, vector_dimension

    def _step2_prepare_collection(self, vector_dimension: int):
        milvus_client = get_milvus_client()

        if not milvus_client:
            self.logger.error("Milvus 连接失败")
            raise MilvusError("Milvus 连接失败")

        collection_name = self.config.tourism_chunks_collection
        with _collection_prepare_lock:
            if not milvus_client.has_collection(collection_name):
                self._create_chunks_collection(collection_name, milvus_client, vector_dimension)

            # Index creation is asynchronous in Milvus. A different import
            # task can observe the collection before its indexes are usable.
            self._load_collection_when_ready(milvus_client, collection_name)

        return milvus_client

    def _load_collection_when_ready(self, client: MilvusClient, collection_name: str):
        deadline = time.monotonic() + _index_ready_timeout

        while True:
            try:
                client.load_collection(collection_name)
                return
            except Exception as exc:
                error_text = str(exc).lower()
                is_index_not_ready = (
                    "index not found" in error_text
                    or "code=700" in error_text
                )
                if not is_index_not_ready or time.monotonic() >= deadline:
                    raise

                self.logger.info(
                    "Milvus collection [%s] index is not ready yet; retrying",
                    collection_name,
                )
                time.sleep(_index_retry_interval)


    def _create_chunks_collection(self, collection_name: str, client: MilvusClient, vector_dimension: int):
        def _build_schema():
            schema = (client.create_schema(auto_id = True, enable_dynamic_field = True)
                      .add_field(field_name = "chunk_id", datatype = DataType.INT64, is_primary = True)
                      .add_field(field_name = "content", datatype = DataType.VARCHAR, max_length = 65535)
                      .add_field(field_name = "title", datatype = DataType.VARCHAR, max_length = 65535)
                      .add_field(field_name = "parent_title", datatype = DataType.VARCHAR, max_length = 65535)
                      .add_field(field_name = "part", datatype = DataType.INT8)
                      .add_field(field_name = "file_title", datatype = DataType.VARCHAR, max_length = 65535)
                      .add_field(field_name = "city", datatype = DataType.VARCHAR, max_length = 65535)
                      # .add_field(field_name = "item_name", datatype = DataType.VARCHAR, max_length = 65535)
                      .add_field(field_name = "sparse_vector", datatype = DataType.SPARSE_FLOAT_VECTOR)
                      .add_field(field_name = "dense_vector", datatype = DataType.FLOAT_VECTOR, dim = vector_dimension))

            return schema

        def _build_index():
            index_params = client.prepare_index_params()

            index_params.add_index(
                field_name = "dense_vector",
                index_name = "dense_vector_index",
                index_type = "AUTOINDEX",
                metric_type = "COSINE"
            )

            index_params.add_index(
                field_name = "sparse_vector",
                index_name = "sparse_inverted_index",
                index_type = "SPARSE_INVERTED_INDEX",
                metric_type = "IP",
                params = {
                    "inverted_index_algo": "DAAT_MAXSCORE",
                    "normalize": True,
                    "quantization": "none"
                }
            )

            return index_params

        client.create_collection(
            collection_name = collection_name,
            schema = _build_schema(),
            index_params = _build_index()
        )

    def _step3_clean_old_data(self, client: MilvusClient, chunks_json_data: list[dict[str, Any]]):
        file_title = chunks_json_data[0].get("file_title")

        try:
            file_title = escape_milvus_string(file_title)
            client.delete(
                collection_name = self.config.tourism_chunks_collection,
                filter = f"file_title=='{file_title}'"
            )
        except Exception as e:
            self.logger.error(f"Milvus 数据删除失败: {str(e)}")
            raise MilvusError(f"Milvus 数据删除失败: {str(e)}")


    def _step4_insert_data(self, client: MilvusClient, chunks_json_data: list[dict[str, Any]]):

        data_to_insert = []
        for item in chunks_json_data:
            item_copy = item.copy()
            if "part" not in item_copy:
                item_copy["part"] = 0

            data_to_insert.append(item_copy)

        insert_result = client.insert(
            collection_name = self.config.tourism_chunks_collection,
            data = data_to_insert
        )

        insert_count = insert_result.get("insert_count", 0)

        insert_ids = insert_result.get("ids", [])

        if insert_ids:
            for index, item in enumerate(chunks_json_data):
                item["chunk_id"] = str(insert_ids[index])

        print(f"成功插入了{insert_count}条数据")

        return chunks_json_data

    def _step5_backup(self, state: ImportGraphState, chunks: list[dict[str, Any]]):
        backup_path = rf"{state.get('output_dir')}\{state.get('file_title')}\{state.get('file_title')}_chunks_chunk_id.json"

        try:
            with open(backup_path, "w", encoding="utf-8") as f_chunks:
                json.dump(
                    chunks,
                    f_chunks,
                    ensure_ascii=False,
                    indent=2
                )
            self.logger.info(f"步骤6：chunks_chunk_id结果备份成功，备份文件路径：{backup_path}")
        except Exception as e:
            # 备份失败仅记录日志，不终止主流程
            self.logger.error(f"步骤6：chunks_chunk_id结果备份失败，错误信息：{str(e)}", exc_info=False)


if __name__ == "__main__":

    node = NodeImportMilvus()

    json_path = r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\output\成都交通指南\成都交通指南_chunks_embeddings.json"

    with open(json_path, "r", encoding="utf-8") as f:
        chunks_json = f.read()

    chunks_embeddings = json.loads(chunks_json)

    init_state = {
        "chunks": chunks_embeddings,
        "file_title": "成都交通指南",
        "output_dir": r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\output"
    }

    res = node.process(init_state)

