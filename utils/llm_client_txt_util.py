"""文本大语言模型客户端工具。

本模块用于替换原 ``utils.llm_client`` 中的文本模型调用，同时保留相同的
``get_llm_client`` 函数名、参数和 LangChain 客户端返回类型。

当 ``VLLM_ENABLE=1`` 时，使用远端 vLLM 服务的 ``TEXT_LLM_*`` 配置；当
``VLLM_ENABLE=0`` 时，继续使用原有远程 API 的 ``OPENAI_*`` 配置。
"""

from typing import Any

from config.app_config import get_config
from langchain_openai import ChatOpenAI


def _build_text_llm_connection_config(
    cfg: Any,
    requested_model: str | None,
) -> dict[str, str]:
    """根据 VLLM_ENABLE 构造文本模型的地址、密钥和模型配置。

    Args:
        cfg: 项目全局配置对象。
        requested_model: 调用方请求的模型名称；仅在 VLLM_ENABLE=0 时使用。

    Returns:
        包含 ``model``、``base_url`` 和 ``api_key`` 的客户端配置字典。

    Raises:
        RuntimeError: 启用 vLLM 但缺少必要的文本模型配置时抛出。
    """

    if cfg.vllm_enable:
        if not cfg.text_llm_openai_api_base:
            raise RuntimeError(
                "VLLM_ENABLE=1 时必须配置 TEXT_LLM_OPENAI_API_BASE，"
                "例如：https://host:8443/v1"
            )
        if not cfg.text_llm_openai_api_key:
            raise RuntimeError(
                "VLLM_ENABLE=1 时必须配置 TEXT_LLM_OPENAI_API_KEY。"
            )
        if not cfg.text_llm_default_model:
            raise RuntimeError(
                "VLLM_ENABLE=1 时必须配置 TEXT_LLM_DEFAULT_MODEL，例如：qwen3-8b"
            )

        # vLLM 服务通常只发布一个文本模型，因此统一使用远端服务名，
        # 避免调用方传入的阿里云模型名与 vLLM 服务模型名不一致。
        return {
            "model": cfg.text_llm_default_model,
            "base_url": cfg.text_llm_openai_api_base,
            "api_key": cfg.text_llm_openai_api_key,
        }

    # 未启用 vLLM 时，保持原有阿里云或其他 OpenAI 兼容远程 API 的调用方式。
    if not cfg.openai_api_base:
        raise RuntimeError(
            "VLLM_ENABLE=0 时必须配置 OPENAI_API_BASE。"
        )
    if not cfg.openai_api_key:
        raise RuntimeError(
            "VLLM_ENABLE=0 时必须配置 OPENAI_API_KEY。"
        )

    return {
        "model": requested_model or cfg.default_model,
        "base_url": cfg.openai_api_base,
        "api_key": cfg.openai_api_key,
    }


def get_llm_client(
    model: str | None = None,
    temperature: float | None = None,
    json_model: bool = False,
) -> ChatOpenAI:
    """创建文本大语言模型客户端。

    Args:
        model: 调用方指定的模型名称。使用 vLLM 时会统一替换为
            ``TEXT_LLM_DEFAULT_MODEL``；未使用 vLLM 时沿用该参数。
        temperature: 生成温度；为空时使用 ``LLM_DEFAULT_TEMPERATURE``。
        json_model: 是否要求模型以 JSON 对象格式返回结果。

    Returns:
        配置完成的 LangChain ``ChatOpenAI`` 客户端。
    """

    cfg = get_config()
    connection_config = _build_text_llm_connection_config(cfg, model)
    client_kwargs: dict[str, Any] = {}

    if json_model:
        # 保留原客户端的 JSON 输出配置，兼容现有结构化调用逻辑。
        client_kwargs["model_kwargs"] = {
            "response_format": {"type": "json_object"}
        }

    return ChatOpenAI(
        model=connection_config["model"],
        temperature=(
            temperature
            if temperature is not None
            else cfg.default_temperature
        ),
        base_url=connection_config["base_url"],
        api_key=connection_config["api_key"],
        **client_kwargs,
    )
