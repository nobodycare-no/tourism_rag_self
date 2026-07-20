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
from utils.llm_client import get_llm_client
from utils.mongo_history import get_recent_messages, save_chat_message


class NodeItemNameConfirm(NodeBase):
    """
    节点功能：确认用户问题中的核心商品名称。
    """

    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> QueryGraphState:

        session_id, original_query = self._step1_validate_param(state)

        # 获取最近10条历史会话记录，保存到state["history"]
        history = get_recent_messages(session_id)
        logger.info(f"步骤2, 获取到{len(history)}条历史消息")

        message_id = save_chat_message(session_id, "user", original_query)
        logger.info(f"步骤3：用户消息已初始保存, ID: {message_id}")

        # 提取信息
        extract_res = self._step4_extract_info(original_query, history)
        # 保存到state["item_names"], state["rewritten_query"]
        item_names = extract_res.get("item_names")
        rewritten_query = extract_res.get("rewritten_query", original_query)

        return state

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

            content = llm.invoke(chat_prompt).content





if __name__ == "__main__":

    # 初始化图状态
    init_state = {
        "original_query": "怎么调他的转印温度？"
    }

    # 创建节点对象
    node_item_name_confirm = NodeItemNameConfirm()
    # 执行节点的单元测试
    result = node_item_name_confirm(init_state)
    # 将返回的图状态进行json序列化
    json_state = json.dumps(result, ensure_ascii=False, indent=4)
    # 输出
    logger.info(json_state)