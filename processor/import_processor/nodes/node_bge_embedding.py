import json
from typing import Any

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.bge_m3_embedding_http_util import generate_embeddings


class NodeBGEEmbedding(BaseNode):

    name = "node_bge_embedding"

    def process(self, state: ImportGraphState):
        # print(self.name)

        chunks = self._step1_validate_input(state)

        output_data = self._step2_generate_embeddings(chunks)

        self._step3_backup(output_data, state)

        return {"chunks": output_data}

    def _step1_validate_input(self, state: ImportGraphState):
        chunks = state.get("chunks")

        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        return chunks

    def _step2_generate_embeddings(self, chunks: list[dict[str, Any]]):
        output_data = []

        batch_size = 10

        for i in range(0, len(chunks), batch_size):
            batch_texts = chunks[i : i + batch_size]
            input_texts= []

            for doc in batch_texts:
                city = doc.get("city", "")

                content = doc.get("content", "")
                input_texts.append(f"{city}\n{content}" if city else content)

            docs_embeddings = generate_embeddings(input_texts)

            for index, doc in enumerate(batch_texts):
                item = doc.copy()

                item["dense_vector"] = docs_embeddings["dense"][index]
                item["sparse_vector"] = docs_embeddings["sparse"][index]

                output_data.append(item)
            self.logger.info(f"成功获取第 {i + 1}-{min(i + len(batch_texts), len(chunks))} 项的嵌入。")

        return output_data

    def _step3_backup(self, embedding_chunks: list[dict[str, Any]], state: ImportGraphState):
        backup_path = rf"{state.get('output_dir')}\{state.get('file_title')}\{state.get('file_title')}_chunks_embeddings.json"

        try:
            with open(backup_path, "w", encoding="utf-8") as f_embeddings:
                json.dump(
                    embedding_chunks,
                    f_embeddings,
                    ensure_ascii=False,
                    indent=2
                )
            self.logger.info(f"步骤6：chunks_embeddings结果备份成功，备份文件路径：{backup_path}")
        except Exception as e:
            self.logger.error(f"步骤6：chunks_embeddings结果备份失败，错误信息：{str(e)}", exc_info=False)



if __name__ == "__main__":
    setup_logging()

    json_path = r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\output\成都交通指南\成都交通指南_chunks_expanded.json"

    with open(json_path, "r", encoding="utf-8") as f:
        chunks_json = f.read()

    chunks_main = json.loads(chunks_json)

    init_state = {
        "chunks": chunks_main,
        "file_title": "成都交通指南",
        "output_dir": r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\output"
    }

    node = NodeBGEEmbedding()

    res = node.process(init_state)

    print(type(res["chunks"]))

    for chunk in res["chunks"]:
        print(chunk["sparse_vector"])





