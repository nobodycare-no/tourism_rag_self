# processor/query_processor/nodes/node_rrf.py

from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from processor.query_processor.logger import logger


class NodeRrf(NodeBase):

    name: str = "node_rrf"

    def process(self, state: QueryGraphState):
        search_embedding_list = [doc.get("entity") for doc in (state.get("embedding_chunks") or [])]
        hyde_embedding_list = [doc.get("entity") for doc in (state.get("hyde_embedding_chunks") or [])]

        rrf_inputs = [
            (search_embedding_list, 1.0),
            (hyde_embedding_list, 1.0)
        ]

        rrf_merge_results = self._rrf_merge(rrf_inputs)

        # 只取文档，不要分数
        rrf_chunks = [doc for doc, _ in rrf_merge_results]

        print(rrf_chunks)

        return {
            "rrf_chunks": rrf_chunks
        }

    def _rrf_merge(self, rrf_inputs: list[tuple[list, int]], k: int = 60, max_results: int = 100):
        chunk_scores = {}
        chunk_data = {}

        for rrf_input, weight in rrf_inputs:
            for rank, doc in enumerate(rrf_input, start = 1):
                chunk_id = doc.get("chunk_id")
                # RRF 公式: score += weight / (k + rank)
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0) + weight / (k + rank)

                chunk_data.setdefault(chunk_id, doc)

        unsorted_results = [(chunk_data[cid], score) for cid, score in chunk_scores.items()]

        sorted_results = sorted(
            unsorted_results,
            key = lambda x: x[1],
            reverse = True
        )

        return sorted_results[:max_results] if max_results else sorted_results


if __name__ == "__main__":
    init_state = {
        "embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
        ],
        "hyde_embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_2", "content": "HyDE搜索结果#3"}},
        ]
    }

    node = NodeRrf()

    node.process(init_state)

