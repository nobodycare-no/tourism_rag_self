from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState


class NodePDFToMD(BaseNode):

    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):

        return state