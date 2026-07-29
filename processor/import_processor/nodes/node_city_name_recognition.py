import json

from pathlib import Path
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from pymilvus import MilvusClient, DataType

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.prompt.item_name_recognition import ITEM_SYSTEM_PROMPT, ITEM_NAME_USER_PROMPT_TEMPLATE
from processor.import_processor.state import ImportGraphState
from utils.bge_embedding import generate_embeddings
from utils.llm_client import get_llm_client
from utils.milvus_client import get_milvus_client
from utils.escape_milvus_string import escape_milvus_string


class NodeCityNameRecognition(BaseNode):

    name = "node_city_name_recognition"

    def process(self, state: ImportGraphState):
        # print(self.name)

        file_title, chunks, cities = self._step1_get_inputs(state)

        # 每个城市生成向量，写入 city_collection
        for city in cities:
            dense_vector, sparse_vector = self._step2_generate_vectors(city)
            self._step3_save_to_milvus(file_title, city, dense_vector, sparse_vector)

        self.logger.info(f"--- 识别完成: {', '.join(cities) if cities else '无城市'} ---")

        # 复制 chunk：每个城市一份
        expanded_chunks = self._step4_expand_chunks(chunks, cities)

        self._step5_backup(expanded_chunks, state)

        self._deduplicate_cities()

        # context = self._step2_build_context(chunks)

        # # print(context)

        # item_name = self._step3_call_llm(file_title, context)

        # print("商品主体名称为:", item_name)

        # chunks = self._step4_update_chunks(state, chunks, item_name)

        # dense_vector, sparse_vector = self._step5_generate_vectors(item_name)

        # # print("稠密向量:", dense_vector)
        # # print("稀疏向量", sparse_vector)

        # self._step6_save_to_milvus(state, file_title, item_name, dense_vector, sparse_vector)
        # #
        # self.logger.info(f"--- 识别完成: {item_name} ---")

        # self._step7_backup(chunks, state)
        #
        return {"chunks": expanded_chunks, "cities": cities}

    def _step1_get_inputs(self, state: ImportGraphState):
        file_title = state.get("file_title")

        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)

        chunks = state.get("chunks")

        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        cities = state.get("cities", [])

        return file_title, chunks, cities

    def _step2_generate_vectors(self, city: str):
        if not city:
            return None, None

        vectors = generate_embeddings([city])

        dense_vector = vectors["dense"][0]
        sparse_vector = vectors["sparse"][0]

        return dense_vector, sparse_vector

    def _step3_save_to_milvus(self, file_title: str, city: str, dense_vector: list[float], sparse_vector: list[float]):
        try:
            milvus_client = get_milvus_client()
            if not milvus_client:
                self.logger.warning("无法获取 Milvus 客户端，跳过城市向量保存")
                return

            collection_name = self.config.tourism_cities_collection
            if not milvus_client.has_collection(collection_name):
                self._create_city_collection(collection_name, milvus_client)
            else:
                milvus_client.load_collection(collection_name)

            data = {"city": city}
            if dense_vector is not None:
                data["dense_vector"] = dense_vector
            if sparse_vector is not None:
                data["sparse_vector"] = sparse_vector

            milvus_client.insert(collection_name=collection_name, data=[data])
            self.logger.info(f"城市 [{city}] 向量已保存")

        except Exception as e:
            self.logger.warning(f"城市向量保存失败 [{city}]: {str(e)}", exc_info=True)

    def _create_city_collection(self, collection_name: str, milvus_client: MilvusClient):
        def _build_schema():
            schema = (milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)
                      .add_field(field_name="pk", datatype=DataType.INT64, is_primary=True)
                      .add_field(field_name="city", datatype=DataType.VARCHAR, max_length=65535)
                      .add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
                      .add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR))
            return schema


        def _build_index():
            index_params = milvus_client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_vector_index",
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 128}
            )

            index_params.add_index(
                field_name="sparse_vector", 
                index_name="sparse_vector_index",
                index_type="SPARSE_INVERTED_INDEX", 
                metric_type="IP",
                params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"})
            return index_params

        milvus_client.create_collection(
            collection_name=collection_name,
            schema=_build_schema(),
            index_params=_build_index()
        )
        milvus_client.load_collection(collection_name)

    def _step4_expand_chunks(self, chunks: list[dict[str, Any]], cities: list[str]):
        # if not cities:
        #     for chunk in chunks:
        #         chunk["city"] = ""
        #     return chunks
        #
        # expanded_chunks = []
        #
        # for chunk in chunks:
        #     for city in cities:
        #         copy = chunk.copy()
        #         copy["city"] = city
        #         expanded_chunks.append(copy)

        if not cities:
            for chunk in chunks:
                chunk.pop("cities", None)  # ← 清除旧列表
                chunk["city"] = ""  # ← 写入空字符串
            return chunks

        expanded_chunks = []
        for chunk in chunks:
            for city in cities:
                copy = chunk.copy()
                copy.pop("cities", None)  # ← 清除旧列表
                copy["city"] = city  # ← 写入单个城市
                expanded_chunks.append(copy)
        
        self.logger.info(f"Chunk 复制完成：{len(chunks)}个 → {len(expanded_chunks)}个")
        return expanded_chunks

    def _step5_backup(self, chunks: list[dict[str, Any]], state: ImportGraphState):
        backup_path = rf"{state.get('output_dir')}\{state.get('file_title')}\{state.get('file_title')}_chunks_expanded.json"
        try:
            with open(Path(backup_path), "w", encoding="utf-8") as f_json:
                json.dump(chunks, f_json, ensure_ascii=False, indent=2)
            self.logger.info(f"chunk_expanded 结果备份成功: {backup_path}")
        except Exception as e:
            self.logger.error(f"chunk_expanded 结果备份失败: {str(e)}", exc_info=False)

    def _deduplicate_cities(self):
        """删除 tourism_cities 中 city 字段重复的记录，保留主键最小的一条"""
        try:
            milvus_client = get_milvus_client()
            if not milvus_client:
                return

            collection_name = self.config.tourism_cities_collection
            milvus_client.load_collection(collection_name)

            all_records = milvus_client.query(
                collection_name=collection_name,
                filter="",
                output_fields=["pk", "city"],
                limit=10000
            )
            if not all_records or len(all_records) <= 1:
                return

            seen = {}
            to_delete = []
            for r in all_records:
                city = r["city"]
                pk = r["pk"]
                if city in seen:
                    if pk < seen[city]:
                        to_delete.append(seen[city])
                        seen[city] = pk
                    else:
                        to_delete.append(pk)
                else:
                    seen[city] = pk

            if to_delete:
                pk_list = ", ".join(str(pk) for pk in to_delete)
                milvus_client.delete(
                    collection_name=collection_name,
                    filter=f"pk in [{pk_list}]"
                )
                self.logger.info(f"城市去重完成，删除了 {len(to_delete)} 条重复记录")
        except Exception as e:
            self.logger.warning(f"城市去重失败: {e}")

if __name__ == "__main__":

    setup_logging()
    node = NodeCityNameRecognition()

    json_path = r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\output\成都交通指南\成都交通指南_chunks.json"

    with open(json_path, "r", encoding="utf-8") as f:
        chunks_json = f.read()

    chunks_main = json.loads(chunks_json)

    init_state = {
        "chunks": chunks_main,
        "file_title": "成都交通指南",
        "output_dir": r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\output",
        "cities": ["成都", "日本"]
    }

    node.process(init_state)
