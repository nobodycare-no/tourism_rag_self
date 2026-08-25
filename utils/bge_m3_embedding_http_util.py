"""通过 HTTP 调用远端 BGE-M3 服务的工具模块。

本模块保留旧版 ``utils.bge_embedding`` 的主要调用方式：

    from utils.bge_m3_embedding_http_util import generate_embeddings
    embeddings = generate_embeddings(["示例文本"])

远端服务地址从环境变量 ``BGE_M3_URL`` 读取，接口请求字段为
``embedding_documents``，返回值保持 ``dense`` 和 ``sparse`` 两个字段。
"""

import os
from typing import Any

import requests
from dotenv import load_dotenv


# 加载项目根目录下的 .env，使本地运行时可以直接读取 BGE_M3_URL。
load_dotenv()

_bge_m3_ef: "BGE_M3HTTPEmbeddingFunction | None" = None
_DEFAULT_TIMEOUT_SECONDS = 120.0


class BGE_M3HTTPEmbeddingFunction:
    """模拟旧版 BGE-M3 embedding 对象，并将编码请求转发到远端 HTTP 服务。"""

    def __init__(self, service_url: str, timeout_seconds: float) -> None:
        """初始化 HTTP embedding 客户端。

        Args:
            service_url: 远端 BGE-M3 服务的完整接口地址，例如
                ``https://example.com/embeddings``。
            timeout_seconds: HTTP 请求超时时间，单位为秒。
        """

        self.service_url = service_url
        self.timeout_seconds = timeout_seconds

    def encode_documents(self, texts: list[str]) -> dict[str, Any]:
        """调用远端 BGE-M3 服务生成文本的稠密向量和稀疏向量。

        Args:
            texts: 待向量化的文本列表。

        Returns:
            与旧版本地模型 ``encode_documents`` 兼容的字典，包含 ``dense``
            和 ``sparse`` 两个字段。

        Raises:
            RuntimeError: 服务地址未配置、请求失败或返回数据格式不正确时抛出。
        """

        if not isinstance(texts, list):
            raise TypeError("texts 必须是 list[str]。")

        if not texts:
            return {"dense": [], "sparse": []}

        if any(not isinstance(text, str) for text in texts):
            raise TypeError("texts 中的每个元素都必须是字符串。")

        try:
            response = requests.post(
                self.service_url,
                json={"embedding_documents": texts},
                headers={"Content-Type": "application/json"},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            response_text = getattr(getattr(error, "response", None), "text", "")
            detail = f"，服务响应：{response_text[:500]}" if response_text else ""
            raise RuntimeError(
                f"BGE-M3 HTTP 服务请求失败：{self.service_url}{detail}"
            ) from error

        try:
            result = response.json()
        except ValueError as error:
            raise RuntimeError("BGE-M3 HTTP 服务返回的内容不是合法 JSON。") from error

        return _normalize_embedding_response(result, expected_count=len(texts))


def _get_service_url() -> str:
    """读取远端 BGE-M3 接口地址，并检查环境变量是否已配置。"""

    service_url = os.getenv("BGE_M3_URL", "").strip()
    if not service_url:
        raise RuntimeError(
            "未配置 BGE_M3_URL，请在 .env 或系统环境变量中设置远端 embeddings 接口地址。"
        )

    return service_url


def _get_timeout_seconds() -> float:
    """读取 HTTP 请求超时时间，默认使用 120 秒。"""

    raw_timeout = os.getenv("BGE_M3_TIMEOUT", str(_DEFAULT_TIMEOUT_SECONDS)).strip()
    try:
        timeout_seconds = float(raw_timeout)
    except ValueError as error:
        raise RuntimeError("环境变量 BGE_M3_TIMEOUT 必须是正数。") from error

    if timeout_seconds <= 0:
        raise RuntimeError("环境变量 BGE_M3_TIMEOUT 必须是正数。")

    return timeout_seconds


def _normalize_sparse_vector(sparse_vector: Any) -> dict[Any, float]:
    """将 HTTP JSON 中的稀疏向量键恢复为旧工具使用的整数键。"""

    if not isinstance(sparse_vector, dict):
        raise RuntimeError("BGE-M3 返回的 sparse 向量必须是字典。")

    normalized_vector: dict[Any, float] = {}
    for key, value in sparse_vector.items():
        try:
            normalized_key: Any = int(key)
        except (TypeError, ValueError):
            normalized_key = key
        normalized_vector[normalized_key] = float(value)

    return normalized_vector


def _normalize_embedding_response(
    result: Any,
    expected_count: int,
) -> dict[str, Any]:
    """校验并标准化远端响应，使其保持旧工具的返回结构和数据类型。"""

    if not isinstance(result, dict):
        raise RuntimeError("BGE-M3 HTTP 服务返回值必须是 JSON 对象。")

    dense = result.get("dense")
    sparse = result.get("sparse")
    if not isinstance(dense, list) or not isinstance(sparse, list):
        raise RuntimeError("BGE-M3 返回值必须同时包含 dense 和 sparse 列表。")

    if len(dense) != expected_count or len(sparse) != expected_count:
        raise RuntimeError(
            "BGE-M3 返回向量数量与请求文本数量不一致："
            f"expected={expected_count}, dense={len(dense)}, sparse={len(sparse)}"
        )

    normalized_dense: list[list[float]] = []
    for vector in dense:
        if not isinstance(vector, list):
            raise RuntimeError("BGE-M3 返回的 dense 向量必须是列表。")
        normalized_dense.append([float(value) for value in vector])

    normalized_sparse = [_normalize_sparse_vector(vector) for vector in sparse]
    return {
        "dense": normalized_dense,
        "sparse": normalized_sparse,
    }


def get_bge_m3_ef() -> BGE_M3HTTPEmbeddingFunction:
    """获取全局复用的 HTTP embedding 客户端。

    该函数保留旧版 ``get_bge_m3_ef`` 的函数名和无参调用方式，避免调用方
    需要感知模型从本地推理切换为远端 HTTP 服务。
    """

    global _bge_m3_ef
    if _bge_m3_ef is None:
        _bge_m3_ef = BGE_M3HTTPEmbeddingFunction(
            service_url=_get_service_url(),
            timeout_seconds=_get_timeout_seconds(),
        )

    return _bge_m3_ef


def generate_embeddings(texts: list) -> dict[str, Any]:
    """生成文本的稠密向量和稀疏向量。

    该函数保留旧版 ``generate_embeddings(texts)`` 的参数和返回结构，内部
    改为请求远端 BGE-M3 HTTP 服务，因此现有业务调用代码无需改写。
    """

    return get_bge_m3_ef().encode_documents(texts)
