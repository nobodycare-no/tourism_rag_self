import json

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState


class NodeImportMilvus(BaseNode):

    name = "node_import_milvus"

    def process(self, state: ImportGraphState):
        # print(self.name)

        chunks_json_data, vector_dimension = self._step1_check_input(state)


        return state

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


if __name__ == "__main__":

    node = NodeImportMilvus()

    json_path = r"D:\260525\phase4_git\knowledge_base\processor\import_processor\outputs\W585\W585_chunks_embeddings.json"

    with open(json_path, "r", encoding="utf-8") as f:
        chunks_json = f.read()

    chunks_embeddings = json.loads(chunks_json)

    init_state = {
        "chunks": chunks_embeddings
    }