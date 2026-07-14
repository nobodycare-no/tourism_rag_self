from config.app_config import get_config
from langchain_openai import ChatOpenAI


def get_llm_client(model: str | None = None, temperature: float | None= None,
                   json_model: bool = False):
    cfg = get_config()

    kwargs = {}

    if json_model:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    client = ChatOpenAI(
        model = model or cfg.default_model,
        temperature = temperature if temperature is not None else cfg.default_temperature,
        base_url = cfg.openai_api_base,
        api_key = cfg.openai_api_key,
        **kwargs
    )

    return client


















# class LLMClient:
#     def __init__ (self):
#         self.config = get_config()
#         self._llm_client_cache = {}
#
#     def get_llm_client(self, model: str | None = None, json_model: bool = False):
#         m = model or self.config.default_model
#
#         key = (m, json_model)
#
#         if key in self._llm_client_cache:
#             return self._llm_client_cache[key]
#
#         client = ChatOpenAI(
#             model = m,
#             temperature = self.config.default_temperature,
#             base_url = self.config.openai_api_base,
#             api_key = self.config.openai_api_key
#         )
#
#         self._llm_client_cache[key] = client
#
#         print(self.config.openai_api_key)
#
#         return client
#
#
# # 创建全局单例
# _llm_client: LLMClient | None = None
#
# def get_llm_client_instance():
#     global _llm_client
#     if _llm_client is None:
#         _llm_client = LLMClient()
#     return _llm_client
#
# if __name__ == "__main__":
#     get_llm_client_instance().get_llm_client()




