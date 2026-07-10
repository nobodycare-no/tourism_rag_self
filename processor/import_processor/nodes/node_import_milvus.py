from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState


class NodeImportMilvus(BaseNode):

    name = "node_import_milvus"

    def process(self, state: ImportGraphState):
        # print(self.name)


        return state