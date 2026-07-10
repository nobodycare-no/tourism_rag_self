from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState


class NodeItemNameRecognition(BaseNode):

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        # print(self.name)


        return state