from langgraph.constants import START, END
from langgraph.graph import StateGraph

from processor.query_processor.nodes.node_answer_output import NodeAnswerOutput
from processor.query_processor.nodes.node_item_name_confirm import NodeItemNameConfirm
from processor.query_processor.nodes.node_rerank import NodeRerank
from processor.query_processor.nodes.node_rrf import NodeRrf
from processor.query_processor.nodes.node_search_embedding import NodeSearchEmbedding
from processor.query_processor.nodes.node_search_embedding_hyde import NodeSearchEmbeddingHyde
from processor.query_processor.nodes.node_web_search_mcp import NodeWebSearchMcp
from processor.query_processor.state import QueryGraphState


class KBQueryWorkflow:
    def __init__(self):
        self.__compiled_graph = None

    @property
    def graph(self):
        if self.__compiled_graph is None:
            self.__compiled_graph = self.build_graph()
        return self.__compiled_graph

    def build_graph(self):
        builder = StateGraph(state_schema = QueryGraphState)

        builder.add_node(NodeItemNameConfirm())
        builder.add_node(NodeSearchEmbedding())
        builder.add_node(NodeSearchEmbeddingHyde())
        builder.add_node(NodeWebSearchMcp())
        builder.add_node(NodeRrf())
        builder.add_node(NodeRerank())
        builder.add_node(NodeAnswerOutput())

        builder.add_edge(START, "NodeItemNameConfirm")

        builder.add_conditional_edges(
            "NodeItemNameConfirm",
            self._route_after_item_name_confirm,
            {
                "NodeAnswerOutput": "NodeAnswerOutput",
                "NodeSearchEmbedding": "NodeSearchEmbedding",
                "NodeSearchEmbeddingHyde": "NodeSearchEmbeddingHyde",
                "NodeWebSearchMcp": "NodeWebSearchMcp"
            }
        )

        builder.add_edge("NodeSearchEmbedding", "NodeRrf")
        builder.add_edge("NodeSearchEmbeddingHyde", "NodeRrf")
        builder.add_edge("NodeWebSearchMcp", "NodeRrf")

        builder.add_edge("NodeRrf", "NodeRerank")
        builder.add_edge("NodeRerank", "NodeAnswerOutput")
        builder.add_edge("NodeAnswerOutput", END)

        graph = builder.compile()

        return graph

    @staticmethod
    def _route_after_item_name_confirm(state: QueryGraphState):
        if state.get("answer"):
            return "NodeAnswerOutput"
        return ["NodeSearchEmbedding", "NodeSearchEmbeddingHyde", "NodeWebSearchMcp"]

    def run(self, state: QueryGraphState, stream: bool = False):
        if stream:
            return self.graph.stream(state, stream_mode = "values")
        else:
            return self.graph.invoke(state)

if __name__ == "__main__":
    graph = KBQueryWorkflow()
    # graph.run({})

    for chunk in graph.run({}, stream = True):
        print(chunk)

    print(graph.graph.get_graph().draw_ascii())





    