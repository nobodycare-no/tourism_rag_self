# processor/query_processor/nodes/node_rerank.py
from typing import Any

from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from processor.query_processor.logger import logger
from utils.bge_rerank_http_util import rerank_documents

# -----------------------------
# Rerank / TopK 全局常量
# -----------------------------
# 动态 TopK 硬上限：最多取前 N 条（<=10）
RERANK_MAX_TOPK: int = 100
# 最小 TopK：至少保留前 N 条（>=1，且 <= RERANK_MAX_TOPK）
RERANK_MIN_TOPK: int = 10 #总数最少条数

# 断崖阈值（绝对，判断高分文档）
RERANK_GAP_ABS: float = 0.5
# 断崖阈值（相对，判断低分文档）
RERANK_GAP_RATIO: float = 0.25


class NodeRerank(NodeBase):

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_rerank"

    def process(self, state: QueryGraphState):
        merged_docs = self._step1_merge_multi_source_docs(state)

        sorted_scored_docs = self._step2_rerank_merged_docs(state, merged_docs)

        # print(sorted_scored_docs)
        cities = state.get("cities", [])

        cutoff_docs = self._step3_cliff_cutoff(sorted_scored_docs)

        # print(cutoff_docs)

        return {"reranked_docs": cutoff_docs}



    def _step1_merge_multi_source_docs(self, state: QueryGraphState):

        merged_docs = []

        for rrf_doc in state.get("rrf_chunks"):

            format_rrf_doc = {
                "chunk_id": rrf_doc.get("chunk_id"),
                "city": rrf_doc.get("city"),
                "content": rrf_doc.get("content"),
                "url": None,
                "source": "local"
            }
            merged_docs.append(format_rrf_doc)

        for web_doc in state.get("web_search_docs"):

            format_web_doc = {
                "chunk_id": None,
                "city": web_doc.get("title"),
                "content": web_doc.get("snippet"),
                "url": web_doc.get("url"),
                "source": "web"
            }

            merged_docs.append(format_web_doc)

        return merged_docs

    def _step2_rerank_merged_docs(self, state: QueryGraphState, merged_docs: list[dict]):
        try:
            user_query = state.get("rewritten_query")

            contents = [doc.get("content") for doc in merged_docs]

            rerank_scores = rerank_documents(user_query, contents)

            # unsorted_scored_docs = []
            #
            # for doc, score in zip(merged_docs, rerank_scores):
            #     unsorted_scored_docs.append({
            #         "chunk_id": doc.get("chunk_id"),
            #         "item_name": doc.get("item_name"),
            #         "content": doc.get("content"),
            #         "url": doc.get("url"),
            #         "source": doc.get("source"),
            #         "score": float(score)
            #     })

            unsorted_scored_docs = [{**merged_doc, "score": float(score)} for
                                    merged_doc, score in zip(merged_docs, rerank_scores)]

            sorted_scored_docs = sorted(
                unsorted_scored_docs,
                key = lambda x: x["score"],
                reverse = True
            )

            return sorted_scored_docs

        except Exception as e:
            logger.error(f"Rerank 重排序失败: {str(e)}")
            return [{**merged_doc, "score": None} for merged_doc in merged_docs]

    def _step3_cliff_cutoff(self, ranked_docs: list[dict]):
        if not ranked_docs:
            return []

        upper_bound = min(RERANK_MAX_TOPK, len(ranked_docs))
        lower_bound = min(RERANK_MIN_TOPK, upper_bound)

        cutoff_pos = upper_bound

        for idx in range(lower_bound - 1, upper_bound - 1):
            current_score = ranked_docs[idx].get("score")
            next_score = ranked_docs[idx + 1].get("score")

            if current_score is None or next_score is None:
                continue

            abs_gap = current_score - next_score

            rel_gap = abs_gap / (abs(current_score) + 1e-6)

            if abs_gap >= RERANK_GAP_ABS or rel_gap >= RERANK_GAP_RATIO:
                cutoff_pos = idx + 1

                logger.debug(f"断崖检测: 位置: {idx + 1}, abs_gap = {abs_gap:.4f}, rel_gap = {rel_gap:.4f}")
                break

        cutoff_docs = ranked_docs[:cutoff_pos]

        return cutoff_docs


if __name__ == "__main__":
    node = NodeRerank()

    init_state = {
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {
                "chunk_id": "local_1",
                "city": "主板维修手册",
                "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"
            },
            {
                "chunk_id": "local_2",
                "city": "闲聊",
                "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"
            },
        ],
        "web_search_docs": [
            {
                "url": "https://example.com/repair",
                "city": "短路查修指南",
                "snippet": "主板通电前先打各主供电电感对地阻值，阻值偏低就是短路。"
            },
            {
                "url": "https://example.com/news",
                "city": "科技新闻",
                "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"
            },
        ],
    }

    node.process(init_state)

