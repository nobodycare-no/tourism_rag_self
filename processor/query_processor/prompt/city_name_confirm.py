# processor/query_processor/prompt/city_name_confirm.py

# ITEM_NAME_EXTRACT_SYSTEM_PROMPT = "你是一个专业的客服助手，擅长理解用户意图和提取关键信息。"
#
# ITEM_NAME_EXTRACT_TEMPLATE = """
# 历史会话：
# {history_text}
#
# 当前用户问题：
# {query}
#
# 请根据历史会话和当前问题，提取用户正在询问的商品名称（item_names）。
# 1. 如果用户明确提到了商品名称，请提取出来。可能有一个或多个，但不能重复。
# 2. 如果用户使用了代词（如"这个"、"它"），请结合历史会话指代消解，确定商品名称。
# 3. 如果无法确定商品名称，item_names 返回空列表。
# 4. 请重新改写用户的问题（rewritten_query），使其成为包含商品名称的独立完整问题，不能俏皮，要用正式，官方的风格提问
#
# """

INTENT_EXTRACT_SYSTEM_PROMPT = "你是一个旅游客服助手，擅长从用户问题中提取目的地城市。"

INTENT_EXTRACT_TEMPLATE = """
历史会话：
{history_text}

当前用户问题：
{query}

请根据历史会话和当前问题，提取用户正在询问的地名（cities）。
1. 如果用户明确提到了地名，请提取出来。可能有一个或多个，但不能重复。
2. 如果用户使用了代词（如"这个"、"它"），请结合历史会话指代消解，确定地名。
3. 如果无法确定地名，cities 返回空列表。
4. 请重新改写用户的问题（rewritten_query），使其成为包含地名的独立完整问题，不能俏皮，要用正式，官方的风格提问
"""