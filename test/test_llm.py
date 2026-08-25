from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from utils.llm_client_txt_util import get_llm_client


ITEM_SYSTEM_PROMPT = "你是一个专业的商品名称识别模型，请根据提供的信息，识别商品名称。"

ITEM_NAME_USER_PROMPT_TEMPLATE = """
请从以下信息中识别出商品名称与型号：
文件名：{file_title}

正文切片（用于辅助识别）：
{context}

要求：
1. 返回内容为字符串形式，最好是带品牌、型号和名称的完整商品名称。比如：苏伯尓5000W大功率电磁炉；
3. 如果无法识别商品名称,请返回我给你传入的file_title和context。
"""

CONTEXT = """
切片1
标题:## 用户指南
内容: ## 用户指南

切片2
标题:## 目录
内容: ## 目录

1 了解计算机....1
1.1 外观介绍....1
1.2 连线与开机....2
1.3 键盘....4
1.3.1 快捷键功能介绍....4
1.3.2 快捷键与功能键切换....4
2 BIOS设置....5
2.1 进入 BIOS 设置界面的方法....5
2.2 查看 BIOS 版本信息、EC 版本信息....5
2.3 恢复 BIOS 默认设置....5
2.4 设置 BIOS 密码....5
2.4.1 BIOS 管理员密码和 BIOS 用户密码（EC 版本为 1.55 及以上的产品适用）....5
2.4.2 BIOS 管理员密码和 BIOS 开机密码（EC 版本低于 1.55 的产品适用）....6
2.5 BIOS 中切换电源上电策略....7
2.6 在 BIOS 中切换 USB 模式....8
3 常见问题....9
4 安全信息....10
4.1 电子设备....10
4.2 对医疗设备的影响....10
4.3 听力保护....10
4.4 易燃易爆区域....10
4.5 操作环境....10
4.6 儿童健康....11
4.7 配件要求....11
4.8 电源安全....11

4.9 电池安全....11
4.10 维护保养....12
4.11 环境保护....12
5 个人信息和数据安全....13
6 法律声明....14
6.1 商标声明....14
6.2 注意....14
6.3 第三方软件声明....14
6.4 责任限制....15
6.5 进出口管制....15
6.6 隐私保护....15

切片3
标题:## 1 了解计算机
内容: ## 1 了解计算机"""


chat_prompt_template = ChatPromptTemplate.from_messages(
                messages = [
                    ("system", ITEM_SYSTEM_PROMPT),
                    ("human", ITEM_NAME_USER_PROMPT_TEMPLATE)
                ]
            )

chat_prompt = chat_prompt_template.invoke({
    "file_title":"W585",
    "context":CONTEXT,
})

# ✅ 打印组装后的 prompt 内容，确认变量是否成功替换
print("=== 组装后的 Prompt ===")
print(chat_prompt.messages[1].content)  # 只打印前 500 字符看看
print("======================")

llm = get_llm_client(model = "qwen3.6-flash")

response = llm.invoke(chat_prompt)
item_name = response.content

print(item_name)
