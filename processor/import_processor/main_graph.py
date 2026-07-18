from langgraph.constants import START, END

from processor.import_processor.base import setup_logging
from processor.import_processor.exceptions import FileProcessingError
from processor.import_processor.nodes.node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.node_entry import NodeEntry
from processor.import_processor.nodes.node_import_milvus import NodeImportMilvus
from processor.import_processor.nodes.node_item_name_recognition import NodeItemNameRecognition
from processor.import_processor.nodes.node_md_img import NodeMDImg
from processor.import_processor.nodes.node_pdf_to_md import NodePDFToMD
from processor.import_processor.state import ImportGraphState
from langgraph.graph import StateGraph

class KBImportWorkflow:
    def __init__(self):

        self.__compiled_graph = None

    @property
    def graph(self):
        if self.__compiled_graph is None:
            self.__compiled_graph = self.build_graph()
        return self.__compiled_graph

    @staticmethod
    def route_after_entry(state: ImportGraphState):
        if state.get("is_md_read_enabled"):
            return "NodeMDImg"
        elif state.get("is_pdf_read_enabled"):
            return "NodePDFToMD"
        else:
            return END

    def build_graph(self):

        builder = StateGraph(ImportGraphState)

        builder.add_node(NodeEntry())
        builder.add_node(NodePDFToMD())
        builder.add_node(NodeMDImg())
        builder.add_node(NodeDocumentSplit())
        builder.add_node(NodeItemNameRecognition())
        builder.add_node(NodeBGEEmbedding())
        builder.add_node(NodeImportMilvus())

        builder.add_edge(START, "NodeEntry")

        builder.add_conditional_edges(
            "NodeEntry",
            self.route_after_entry,
            {
                "NodePDFToMD": "NodePDFToMD",
                "NodeMDImg": "NodeMDImg",
                END: END
            }
        )
        builder.add_edge("NodePDFToMD", "NodeMDImg")
        builder.add_edge("NodeMDImg", "NodeDocumentSplit")
        builder.add_edge("NodeDocumentSplit", "NodeItemNameRecognition")
        builder.add_edge("NodeItemNameRecognition", "NodeBGEEmbedding")
        builder.add_edge("NodeBGEEmbedding", "NodeImportMilvus")

        graph = builder.compile()

        return graph

    def run(self, state: ImportGraphState, stream: bool = False):
        if stream:
            return self.graph.stream(state, stream_mode = "values")
        else:
            return self.graph.invoke(state)

if __name__ == "__main__":

    setup_logging()
    graph = KBImportWorkflow()

    # init_state = {"is_md_read_enabled": False, "is_pdf_read_enabled": True}
    #
    # response1 = graph.run(state = init_state, stream = True)
    #
    # for event in response1:
    #     print(event)

    # response2 =  graph.run(init_state)
    #
    # print(response2)




    # init_state_pdf = {"import_file_path": r"D:\260525\phase4_git\knowledge_base\processor\import_processor\inputs\LJ2268系列用户手册.pdf",
    #               "input_dir": r"D:\260525\phase4_git\knowledge_base\processor\import_processor\inputs",
    #               "output_dir": r"D:\260525\phase4_git\knowledge_base\processor\import_processor\outputs"}
    #
    # graph.run(init_state_pdf)



    init_state_md = {"import_file_path": r"D:\260525\phase4_git\knowledge_base\processor\import_processor\inputs\hak180使用说明书\hak180使用说明书.md",
                  "input_dir": r"D:\260525\phase4_git\knowledge_base\processor\import_processor\inputs",
                  "output_dir": r"D:\260525\phase4_git\knowledge_base\processor\import_processor\outputs"}

    graph.run(init_state_md)


