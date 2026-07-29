# processor/query_processor/nodes/node_web_search_mcp.py
import asyncio
import re

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from processor.query_processor.logger import logger


class NodeWebSearchMcp(NodeBase):

    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState):
        rewritten_query = state.get("rewritten_query", "")

        docs = []

        if rewritten_query:
            result = asyncio.run(self._mcp_call(rewritten_query))
            # print(result)
            if result:
                docs = self._format_search_results(result)

                # print(docs)

                # docs.append({
                #     "title": title,
                #     "url": url,
                #     "content": content
                # })

        return {"web_search_docs": docs}

    async def _mcp_call(self, rewritten_query: str):
        mcp_client = MultiServerMCPClient({
            "tavily": {
                "transport": "sse",
                "url": f"{self.config.tavily_base_url}",
                "headers": {
                    "Authorization": f"Bearer {self.config.tavily_api_key}"
                }
            }
        })

        try:
            async with mcp_client.session("tavily") as session:
                tools = await load_mcp_tools(session)
                # for tool in tools:
                #     print(tool)
                #     print(tool.args_schema)
                result = await tools[0].ainvoke({"query": rewritten_query})
                # print(result)
                # print("===== RAW RESULT =====")
                # print(repr(result))  # repr 可以看到换行符等不可见字符
                # print("===== RAW TEXT =====")
                # print(result[0]["text"][:1000])  # 先看前 2000 字符
                return result
        except Exception as e:
            logger.error(f"调用mcp工具时出错: {e}")
            return []

    import re

    def _format_search_results(self, result: list):
        docs = []
        full_text = result[0]["text"]

        # 匹配 Title: xxx \n URL: xxx \n Content: xxx（Content 到下一个 Title 或文末为止）
        pattern = r'Title:\s*(.+?)\nURL:\s*(.+?)\nContent:\s*(.+?)(?=\n\nTitle:|\Z)'
        matches = re.findall(pattern, full_text, re.DOTALL)

        for title, url, snippet in matches:
            title = title.strip()
            url = url.strip()
            snippet = snippet.strip()

            # 过滤掉网页导航栏/菜单项（URL 无效）
            if not url or url.startswith("+"):
                continue

            docs.append({
                "title": title,
                "url": url,
                "snippet": snippet[:500],  # 截断过长内容
            })

        return docs

if __name__ == "__main__":
    node = NodeWebSearchMcp()
    init_state = {
        "rewritten_query": "请问成都有哪些推荐的旅游路线和景点？",
    }

    node.process(init_state)




