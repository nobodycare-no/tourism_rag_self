"""通过 HTTP 调用远端 BGE Reranker 服务的工具模块。

本模块保留旧版 ``utils.reranker_http`` 的调用方式：

    from utils.bge_rerank_http_util import rerank_documents
    scores = rerank_documents("查询内容", ["候选文档一", "候选文档二"])

远端服务地址从环境变量 ``BGE_RERANKER_URL`` 读取，请求字段为 ``query``
和 ``documents``，返回值中的 ``scores`` 会转换为旧工具使用的分数列表。
"""

import os
from typing import Any

import requests
from dotenv import load_dotenv


# 加载项目根目录下的 .env，使本地运行时可以直接读取 BGE_RERANKER_URL。
load_dotenv()

_DEFAULT_TIMEOUT_SECONDS = 120.0


def _get_service_url() -> str:
    """读取远端 reranker 接口地址，并检查环境变量是否已配置。"""

    service_url = os.getenv("BGE_RERANKER_URL", "").strip()
    if not service_url:
        raise RuntimeError(
            "未配置 BGE_RERANKER_URL，请在 .env 或系统环境变量中设置远端 rerank 接口地址。"
        )

    return service_url


def _get_timeout_seconds() -> float:
    """读取 HTTP 请求超时时间，默认使用 120 秒。"""

    raw_timeout = os.getenv(
        "BGE_RERANKER_TIMEOUT",
        str(_DEFAULT_TIMEOUT_SECONDS),
    ).strip()
    try:
        timeout_seconds = float(raw_timeout)
    except ValueError as error:
        raise RuntimeError("环境变量 BGE_RERANKER_TIMEOUT 必须是正数。") from error

    if timeout_seconds <= 0:
        raise RuntimeError("环境变量 BGE_RERANKER_TIMEOUT 必须是正数。")

    return timeout_seconds


def _normalize_scores(result: Any, expected_count: int) -> list[float]:
    """校验并标准化远端返回的 scores，保持与输入文档数量一致。"""

    if not isinstance(result, dict):
        raise RuntimeError("BGE Reranker HTTP 服务返回值必须是 JSON 对象。")

    scores = result.get("scores")
    if not isinstance(scores, list):
        raise RuntimeError("BGE Reranker HTTP 服务返回值必须包含 scores 列表。")

    if len(scores) != expected_count:
        raise RuntimeError(
            "BGE Reranker 返回分数数量与 documents 数量不一致："
            f"expected={expected_count}, actual={len(scores)}"
        )

    try:
        return [float(score) for score in scores]
    except (TypeError, ValueError) as error:
        raise RuntimeError("BGE Reranker 返回的 scores 中包含无法转换为浮点数的值。") from error


def rerank_documents(query: str, documents: list[str]) -> list[float]:
    """调用远端 BGE Reranker 服务并返回文档相关性分数列表。

    该函数保留旧版 ``utils.reranker_http.rerank_documents`` 的函数名、参数
    和返回值类型，因此现有业务代码只需要替换 import，不需要修改调用逻辑。

    Args:
        query: 用于判断相关性的查询文本。
        documents: 待重排序的候选文档列表。

    Returns:
        与 documents 一一对应的浮点分数列表，顺序与输入 documents 保持一致。

    Raises:
        RuntimeError: 环境变量未配置、HTTP 请求失败或服务返回格式错误时抛出。
        TypeError: query 或 documents 的类型不符合要求时抛出。
    """

    if not isinstance(query, str):
        raise TypeError("query 必须是字符串。")

    if not isinstance(documents, list):
        raise TypeError("documents 必须是 list[str]。")

    if any(not isinstance(document, str) for document in documents):
        raise TypeError("documents 中的每个元素都必须是字符串。")

    if not documents:
        return []

    try:
        response = requests.post(
            _get_service_url(),
            json={"query": query, "documents": documents},
            headers={"Content-Type": "application/json"},
            timeout=_get_timeout_seconds(),
        )
        response.raise_for_status()
    except requests.RequestException as error:
        response_text = getattr(getattr(error, "response", None), "text", "")
        detail = f"，服务响应：{response_text[:500]}" if response_text else ""
        raise RuntimeError(f"BGE Reranker HTTP 服务请求失败{detail}") from error

    try:
        result = response.json()
    except ValueError as error:
        raise RuntimeError("BGE Reranker HTTP 服务返回的内容不是合法 JSON。") from error

    return _normalize_scores(result, expected_count=len(documents))
