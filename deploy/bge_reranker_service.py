"""BGE Reranker 本地模型 HTTP 服务。

启动示例::

    uvicorn bge_reranker_service:app --host 0.0.0.0 --port 6008

默认模型目录为 /usr-data/models/BAAI/bge-reranker-large。服务使用
FlagEmbedding 加载本地模型，并通过 POST /v1/rerank 提供相关性分数。
"""

from asyncio import Lock
from contextlib import asynccontextmanager
import logging
import os
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from FlagEmbedding import FlagReranker


logger = logging.getLogger("bge_reranker_service")

DEFAULT_MODEL_PATH = "/usr-data/models/BAAI/bge-reranker-large"
reranker_model: FlagReranker | None = None
inference_lock = Lock()


class RerankRequest(BaseModel):
    """定义 reranker 请求的 JSON 数据结构。"""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        description="用于判断相关性的查询文本。",
    )
    documents: list[str] = Field(
        ...,
        min_length=1,
        description="需要与 query 逐一计算相关性分数的文档列表。",
    )


class RerankResponse(BaseModel):
    """定义与现有项目 reranker 调用逻辑兼容的响应结构。"""

    scores: list[float] = Field(
        ...,
        description="与 documents 一一对应的相关性分数，顺序保持不变。",
    )


def _read_bool_environment(name: str, default: bool) -> bool:
    """读取布尔型环境变量，并转换常见的真值字符串。"""

    value = os.getenv(name)
    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _get_device() -> str:
    """读取设备配置，未配置时自动选择第一块可用 GPU 或 CPU。"""

    configured_device = os.getenv("RERANKER_DEVICE")
    if configured_device:
        return configured_device

    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _get_positive_integer_environment(name: str, default: int) -> int:
    """读取正整数环境变量，配置错误时抛出明确的启动异常。"""

    value = os.getenv(name)
    if value is None or not value.strip():
        return default

    try:
        parsed_value = int(value)
    except ValueError as error:
        raise RuntimeError(f"环境变量 {name} 必须是正整数。") from error

    if parsed_value <= 0:
        raise RuntimeError(f"环境变量 {name} 必须是正整数。")

    return parsed_value


def _load_reranker_model() -> FlagReranker:
    """从本地模型目录加载 reranker，并应用设备、精度和长度配置。"""

    model_path = os.getenv("RERANKER_MODEL_PATH", DEFAULT_MODEL_PATH)
    if not os.path.isdir(model_path):
        raise RuntimeError(f"reranker 模型目录不存在：{model_path}")

    device = _get_device()
    use_fp16 = _read_bool_environment(
        "RERANKER_FP16",
        default=device.startswith("cuda"),
    )
    batch_size = _get_positive_integer_environment("RERANKER_BATCH_SIZE", 32)
    max_length = _get_positive_integer_environment("RERANKER_MAX_LENGTH", 512)

    logger.info(
        "正在加载 reranker 模型：path=%s, device=%s, use_fp16=%s, "
        "batch_size=%s, max_length=%s",
        model_path,
        device,
        use_fp16,
        batch_size,
        max_length,
    )
    model = FlagReranker(
        model_name_or_path=model_path,
        use_fp16=use_fp16,
        devices=device,
        batch_size=batch_size,
        max_length=max_length,
        normalize=True,
    )
    logger.info("reranker 模型加载完成。")
    return model


def _normalize_scores(raw_scores: Any, expected_count: int) -> list[float]:
    """将模型返回的标量或数组分数转换为标准 Python 浮点列表。"""

    if isinstance(raw_scores, (list, tuple)):
        scores = raw_scores
    else:
        scores = [raw_scores]

    normalized_scores = [float(score) for score in scores]
    if len(normalized_scores) != expected_count:
        raise RuntimeError("返回分数数量与 documents 数量不一致。")

    return normalized_scores


def _rerank_documents(query: str, documents: list[str]) -> RerankResponse:
    """调用 reranker 模型计算分数，并保持输入文档顺序不变。"""

    if reranker_model is None:
        raise RuntimeError("reranker 模型尚未加载。")

    sentence_pairs = [(query, document) for document in documents]
    raw_scores = reranker_model.compute_score(sentence_pairs, normalize=True)
    return RerankResponse(
        scores=_normalize_scores(raw_scores, expected_count=len(documents)),
    )


def _validate_request(request: RerankRequest) -> None:
    """校验 query 和 documents，防止空白文本进入模型推理。"""

    if not request.query.strip():
        raise HTTPException(status_code=422, detail="query 不能是空白文本。")

    for index, document in enumerate(request.documents):
        if not document.strip():
            raise HTTPException(
                status_code=422,
                detail=f"documents[{index}] 不能是空白文本。",
            )


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """在 FastAPI 启动时加载 reranker，并在服务关闭时释放模型引用。"""

    global reranker_model
    reranker_model = _load_reranker_model()
    yield
    reranker_model = None


app = FastAPI(
    title="BGE Reranker Service",
    description="提供本地 BGE reranker 模型相关性评分服务。",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check() -> dict[str, str]:
    """返回服务和 reranker 模型的健康状态。"""

    if reranker_model is None:
        raise HTTPException(status_code=503, detail="reranker 模型尚未加载。")

    return {"status": "ok"}


@app.post("/v1/rerank", response_model=RerankResponse)
async def rerank(request: RerankRequest) -> RerankResponse:
    """接收 query 和 documents，返回对应的归一化相关性分数。"""

    _validate_request(request)
    try:
        async with inference_lock:
            return _rerank_documents(request.query, request.documents)
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("reranker 相关性评分失败。")
        raise HTTPException(
            status_code=500,
            detail="reranker 相关性评分失败，请检查服务日志。",
        ) from error
