# processor/query_processor/nodes/node_item_name_confirm.py

import json
from typing import TypedDict, Any

from langchain_core.prompts import ChatPromptTemplate

from processor.import_processor.exceptions import StateFieldError
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.item_name_confirm import ITEM_NAME_EXTRACT_SYSTEM_PROMPT, \
    ITEM_NAME_EXTRACT_TEMPLATE
from processor.query_processor.state import QueryGraphState
from processor.query_processor.logger import logger
from utils.bge_embedding import generate_embeddings
from utils.llm_client import get_llm_client
from utils.milvus_client import get_milvus_client
from utils.milvus_search import create_hybrid_search_requests, hybrid_search
from utils.mongo_history import get_recent_messages, save_chat_message, update_message_item_names


class NodeItemNameConfirm(NodeBase):

    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState):

        session_id, original_query = self._step1_validate_param(state)

        # 获取最近10条历史会话记录，保存到state["history"]
        history = get_recent_messages(session_id)
        logger.info(f"步骤2, 获取到{len(history)}条历史消息")

        message_id = save_chat_message(session_id, "user", original_query)
        logger.info(f"步骤3：用户消息已初始保存, ID: {message_id}")

        # 提取信息
        extracted_res = self._step4_extract_info(original_query, history)
        # 保存到state["item_names"], state["rewritten_query"]
        item_names = extracted_res.get("item_names")
        rewritten_query = extracted_res.get("rewritten_query", original_query)

        # print("item_names为:")
        # for item_name in item_names:
        #     print(item_name)
        #
        # print("rewritten_query为:")
        # print(rewritten_query)

        align_result = {}
        if item_names:
            query_results = self._step5_vectorize_and_query(item_names)
            align_result = self._step6_align_item_names(query_results)

            # print("query_results为:")
            # for query_result in query_results:
            #     print(query_result)
            #
            # print("align_result为:")
            # print(align_result)
        else:
            logger.info("未提取到商品名，跳过向量检索")

        # 存入state["item_names"], state["answer"]
        item_names, answer = self._step7_check_confirmation(state, align_result, history)

        self._step8_write_history(state, session_id, rewritten_query, message_id, answer, item_names)


        return {
            "history": history,
            "item_names": item_names,
            "rewritten_query": rewritten_query,
            "answer": answer
        }

    def _step1_validate_param(self, state: QueryGraphState):
        session_id = state.get("session_id")
        if not session_id:
            raise StateFieldError(field_name="session_id", message="session_id is required", expected_type=str)

        original_query = state.get("original_query")
        if not original_query:
            raise StateFieldError(field_name="original_query", message="original_query is required", expected_type=str)

        return session_id, original_query

    def _step4_extract_info(self, original_query: str, history: list[dict[str, Any]]):
        class LLMResponse(TypedDict):
            item_names: list[str]
            rewritten_query: str
        try:
            llm = get_llm_client(model = "qwen3.7-max").with_structured_output(schema = LLMResponse)

            history_text = ''
            for msg in history:
                role = msg.get("role")
                content = msg.get("text")
                history_text += f"{role}: {content}\n"

            chat_prompt_template = ChatPromptTemplate.from_messages(
                messages = [
                    ("system", ITEM_NAME_EXTRACT_SYSTEM_PROMPT),
                    ("human", ITEM_NAME_EXTRACT_TEMPLATE)
                ]
            )

            chat_prompt = chat_prompt_template.invoke({
                "history_text": history_text,
                "query": original_query
            })

            # print("chat prompt为", chat_prompt)

            extracted_res = llm.invoke(chat_prompt)

            # 把json转为字典
            # extracted_res = json.loads(content)

            if "item_names" not in extracted_res:
                extracted_res["item_names"] = []
            if "rewritten_query" not in extracted_res:
                extracted_res["rewritten_query"] = original_query

            extracted_res["item_names"] = [self._name_filter(name) for name in extracted_res["item_names"]]

            return extracted_res

        except Exception as e:
            logger.error(f"大模型调用异常: {e}")
            return {"item_names": [], "rewritten_query": original_query}

    @staticmethod
    def _name_filter(name: str):
        filter_name = name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")

        return filter_name

    def _step5_vectorize_and_query(self, item_names: list[str]):
        query_results = []

        # query_results = [
        #                     {
        #                         "extracted_name": "提取的原始商品名",  # 如"苹果15"
        #                         "matches": [                          # 该商品名的TopN匹配结果，无则空列表
        #                             {
        #                                 "item_name": "数据库中的商品名",  # Milvus中存储的标准化商品名
        #                                 "score": 0.98                  # 混合搜索的相似度评分（0-1，越高越相似）
        #                             },
        #                             ...
        #                         ]
        #                     },
        #                     ...
        #                 ]

        milvus_client = get_milvus_client()

        if not milvus_client:
            logger.error("连接milvus失败")
            return query_results

        collection_name = self.config.item_name_collection

        embeddings = generate_embeddings(item_names)

        for i, item_name in enumerate(item_names):
            try:
                dense_vector = embeddings["dense"][i]
                sparse_vector = embeddings["sparse"][i]

                reqs = create_hybrid_search_requests(
                    dense_vector = dense_vector,
                    sparse_vector = sparse_vector,
                    limit = 5
                )

                search_res = hybrid_search(
                    client = milvus_client,
                    collection_name = collection_name,
                    ranker_weights = (0.8, 0.2),
                    norm_score = True,
                    limit = 5,
                    reqs = reqs,
                    output_fields = ["item_name"]
                )

                # search_res = [
                #     [                                          # ← 第一层列表：一次查询对应一层
                #         {
                #             "id": 452954279344999999,          # Milvus 主键
                #             "distance": 0.98,                  # 加权融合后的最终得分（0~1）
                #             "entity": {
                #                 "item_name": "HAK180烫金机"    # output_fields 指定的字段
                #             }
                #         },
                #         {
                #             "id": 452954279344999998,
                #             "distance": 0.95,
                #             "entity": {
                #                 "item_name": "HAK181烫金机"
                #             }
                #         },
                #         {
                #             "id": 452954279344999997,
                #             "distance": 0.82,
                #             "entity": {
                #                 "item_name": "HAK180A烫金机"
                #             }
                #         },
                #         ...
                #     ]
                # ]

                matches = []

                if search_res:
                    for hit in search_res[0]:
                        matches.append(
                            {
                                "milvus_item_name": hit.get("entity", {}).get("item_name"),
                                "score": hit.get("distance")
                            }
                        )

                query_results.append({
                    "extracted_name": item_name,
                    "matches": matches
                })

            except Exception as e:
                logger.error(f"查询商品名{item_names[i]}时出错: {e}")

        return query_results

    def _step6_align_item_names(self, query_results: list[dict[str, Any]]):
        # 大于0.85分的商品名列表
        confirmed_item_names: list[str] = []

        # 大于0.6小于0.85的商品名列表
        options: list[str] = []

        for res in query_results:

            matches = res.get("matches", []) or []

            if not matches:
                continue

            high = [m.get("milvus_item_name") for m in matches if m.get("score", 0) > 0.85]

            mid = [m.get("milvus_item_name") for m in matches if 0.6 <= m.get("score", 0) < 0.85]

            if high:
                confirmed_item_names.extend(high)
                continue

            if mid:
                options.extend(mid[:3])

        align_result = {
            "confirmed_item_names": confirmed_item_names,
            "options": options
        }

        return align_result

    def _step7_check_confirmation(self, state: QueryGraphState, align_result: dict[str, list], history: list[dict]):
        confirmed = align_result.get("confirmed_item_names", [])

        options = align_result.get("options", [])

        item_names = []

        answer = ''

        if confirmed:
            # 批量获取未关联商品名的消息id
            ids_to_update = []
            for msg in history:
                if not msg.get("item_names"):
                    mid = msg.get("_id")
                    if mid:
                        ids_to_update.append(str(mid))

            # 开始更新
            if ids_to_update:
                update_message_item_names(ids_to_update, confirmed)

            item_names = confirmed
            return item_names, answer

        if options:
            option_str = "、".join(options)
            answer = f"您是想问以下哪个产品: {option_str}? 请明确一下型号"

        return item_names, answer

    def _step8_write_history(self, state: QueryGraphState, session_id: str, rewritten_query: str, message_id: str, answer: str, item_names: list[str]):
        if answer:
            save_chat_message(
                session_id = session_id,
                role = "assistant",
                text = answer,
                rewritten_query = "",
                item_names = item_names
            )

        save_chat_message(
            session_id = session_id,
            role = "user",
            text = state["original_query"],
            rewritten_query = rewritten_query,
            item_names = item_names,
            message_id = message_id
        )


if __name__ == "__main__":

    # 初始化图状态
    init_state = {
        "original_query": "联想LJ2268系列激光打印机是个什么玩意？",
        "session_id": "test_session"
    }

    # 创建节点对象
    node_item_name_confirm = NodeItemNameConfirm()
    # 执行节点的单元测试
    result = node_item_name_confirm.process(init_state)
    # 将返回的图状态进行json序列化
    # json_state = json.dumps(result, ensure_ascii=False, indent=4)
    # 输出
    # logger.info(json_state)