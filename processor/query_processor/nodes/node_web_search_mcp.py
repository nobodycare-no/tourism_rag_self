# processor/query_processor/nodes/node_web_search_mcp.py
import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient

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

                print(docs)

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
            tools = await mcp_client.get_tools()
            # for tool in tools:
            #     print(tool)
            #     print(tool.args_schema)
            result = await tools[0].ainvoke({"query": rewritten_query})
            # print(result)
            return result
        except Exception as e:
            logger.error(f"调用mcp工具时出错: {e}")
            return []

    def _format_search_results(self, result: list):
        docs = []

        full_text = result[0]["text"]

        results = full_text.split("\n\n")
        for result in results:
            lines = result.split("\n")
            if len(lines) < 3:
                continue

            title = lines[0].replace("Title: ", "").strip()
            url = lines[1].replace("URL: ", "").strip()
            snippet = "\n".join(lines[2:]).replace("Content: ", "").strip()

            if not snippet:
                continue

            docs.append({
                "title": title,
                "url": url,
                "snippet": snippet
            })

        return docs

if __name__ == "__main__":
    node = NodeWebSearchMcp()
    init_state = {
        "rewritten_query": "brother HAK180烫金机，如何调节转印温度？",
    }

    node.process(init_state)




