from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState


class NodeDocumentSplit(BaseNode):

    name = "node_document_split"

    def process(self, state: ImportGraphState):


        return state