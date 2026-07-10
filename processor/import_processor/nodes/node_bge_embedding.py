from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState


class NodeBGEEmbedding(BaseNode):

    name = "node_bge_embedding"

    def process(self, state: ImportGraphState):
        # print(self.name)

        return state