from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState


class NodeMDImg(BaseNode):

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        # print(self.name)


        return state