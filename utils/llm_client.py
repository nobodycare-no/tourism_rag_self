from config.app_config import get_config
from langchain_openai import ChatOpenAI


def _is_vision_model(cfg, requested_model: str | None) -> bool:
    """判断当前请求是否为视觉模型请求，视觉模型继续使用原有远程 API。"""

    if not requested_model:
        return False

    normalized_model = requested_model.lower()
    configured_vision_model = (cfg.vl_model or "").lower()
    return (
        requested_model == cfg.vl_model
        or (configured_vision_model and normalized_model == configured_vision_model)
        or "-vl-" in normalized_model
        or normalized_model.endswith("-vl")
        or "vision" in normalized_model
    )


def _build_llm_connection_config(cfg, requested_model: str | None) -> dict:
    """根据 VLLM_ENABLE 和模型类型选择 vLLM 或原有远程 API 配置。"""

    # 文本模型在开启 vLLM 时使用 TEXT_LLM_* 环境变量配置的本地服务。
    if cfg.vllm_enable and not _is_vision_model(cfg, requested_model):
        if not cfg.text_llm_openai_api_base:
            raise RuntimeError(
                "VLLM_ENABLE=1 时必须配置 TEXT_LLM_OPENAI_API_BASE，"
                "例如：https://host:8443/v1"
            )
        if not cfg.text_llm_default_model:
            raise RuntimeError(
                "VLLM_ENABLE=1 时必须配置 TEXT_LLM_DEFAULT_MODEL，例如：qwen3-8b"
            )

        # vLLM 通常只发布一个文本模型，因此忽略业务层传入的远程模型名，
        # 统一使用 TEXT_LLM_DEFAULT_MODEL，避免 vLLM 因模型名不匹配而拒绝请求。
        return {
            "model": cfg.text_llm_default_model,
            "base_url": cfg.text_llm_openai_api_base,
            "api_key": cfg.text_llm_openai_api_key,
        }

    # VLLM_ENABLE=0，或当前请求属于视觉模型时，保持原有远程 API 方案不变。
    return {
        "model": requested_model or cfg.default_model,
        "base_url": cfg.openai_api_base,
        "api_key": cfg.openai_api_key,
    }


def get_llm_client(model: str | None = None, temperature: float | None= None,
                   json_model: bool = False):
    cfg = get_config()

    kwargs = {}

    if json_model:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}

    # 根据环境变量选择自部署 vLLM 服务或原有远程 LLM API。
    connection_config = _build_llm_connection_config(cfg, model)
    client = ChatOpenAI(
        model = connection_config["model"],
        temperature = temperature if temperature is not None else cfg.default_temperature,
        base_url = connection_config["base_url"],
        api_key = connection_config["api_key"],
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




