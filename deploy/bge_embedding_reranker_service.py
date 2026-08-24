"""BGE-M3 和 BGE Reranker 本地模型 HTTP 服务。

启动示例::

    uvicorn bge_reranker_service:app --host 0.0.0.0 --port 6008

服务在同一个 FastAPI 进程中同时加载两个模型：BGE-M3 通过 POST
/embeddings 提供稠密和稀疏向量，BGE Reranker 通过 POST /v1/rerank
提供相关性分数。两个接口可以共用同一个端口。
"""

from asyncio import Lock
from contextlib import asynccontextmanager
import logging
import os
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from FlagEmbedding import FlagReranker
from pymilvus.model.hybrid import BGEM3EmbeddingFunction


logger = logging.getLogger("bge_reranker_service")

DEFAULT_EMBEDDING_MODEL_PATH = "/usr-data/models/BAAI/bge-m3"
DEFAULT_RERANKER_MODEL_PATH = "/usr-data/models/BAAI/bge-reranker-large"
embedding_model: BGEM3EmbeddingFunction | None = None
reranker_model: FlagReranker | None = None
inference_lock = Lock()


class EmbeddingRequest(BaseModel):
    """定义 BGE-M3 向量化请求的 JSON 数据结构。"""

    model_config = ConfigDict(extra="forbid")

    embedding_documents: list[str] = Field(
        ...,
        min_length=1,
        description="待生成稠密向量和稀疏向量的文本列表。",
    )


class EmbeddingResponse(BaseModel):
    """定义与现有项目向量工具兼容的 BGE-M3 响应结构。"""

    dense: list[list[float]] = Field(
        ...,
        description="文本对应的稠密向量列表。",
    )
    sparse: list[dict[str, float]] = Field(
        ...,
        description="文本对应的稀疏向量列表，键为词元 ID 的字符串形式。",
    )


class RerankRequest(BaseModel):
    """定义重排序请求的 JSON 数据结构。"""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        description="用于判断相关性的用户查询。",
    )
    documents: list[str] = Field(
        ...,
        min_length=1,
        description="需要与查询逐一计算相关性分数的文档列表。",
    )


class RerankResponse(BaseModel):
    """定义与现有项目调用方兼容的重排序响应结构。"""

    scores: list[float] = Field(
        ...,
        description="与 documents 一一对应的相关性分数，顺序与输入文档保持一致。",
    )


def _read_bool_environment(name: str, default: bool) -> bool:
    """读取布尔型环境变量，并将常见的真值字符串转换为布尔值。"""

    value = os.getenv(name)
    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _get_device() -> str:
    """读取推理设备配置，未显式配置时自动选择可用 GPU 或 CPU。"""

    configured_device = os.getenv("RERANKER_DEVICE")
    if configured_device:
        return configured_device

    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _get_bge_device() -> str:
    """读取 BGE-M3 的推理设备配置，默认自动选择 GPU 或 CPU。"""

    configured_device = os.getenv("BGE_DEVICE")
    if configured_device:
        return configured_device

    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _get_positive_integer_environment(
    name: str,
    default: int,
) -> int:
    """读取正整数环境变量，并在配置无效时给出明确的启动错误。"""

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


def _get_model_path() -> str:
    """读取 reranker 模型目录配置，默认使用服务器上的本地模型目录。"""

    return os.getenv("RERANKER_MODEL_PATH", DEFAULT_RERANKER_MODEL_PATH)


def _load_embedding_model() -> BGEM3EmbeddingFunction:
    """加载本地 BGE-M3 模型，为 /embeddings 接口准备向量化能力。"""

    model_path = os.getenv("BGE_M3_MODEL_PATH", DEFAULT_EMBEDDING_MODEL_PATH)
    if not os.path.isdir(model_path):
        raise RuntimeError(f"BGE-M3 模型目录不存在：{model_path}")

    device = _get_bge_device()
    use_fp16 = _read_bool_environment(
        "BGE_FP16",
        default=device.startswith("cuda"),
    )
    logger.info(
        "正在加载 BGE-M3 模型：path=%s, device=%s, use_fp16=%s",
        model_path,
        device,
        use_fp16,
    )

    model = BGEM3EmbeddingFunction(
        model_name=model_path,
        device=device,
        use_fp16=use_fp16,
    )
    logger.info("BGE-M3 模型加载完成。")
    return model


def _load_reranker_model() -> FlagReranker:
    """加载本地 BGE reranker 模型，并按照环境变量配置推理参数。"""

    model_path = _get_model_path()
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


def _convert_embedding_result(
    embeddings: dict[str, Any],
    document_count: int,
) -> EmbeddingResponse:
    """将 BGE-M3 原始返回值转换为可直接 JSON 序列化的响应对象。"""

    dense_embeddings = embeddings["dense"]
    sparse_embeddings = embeddings["sparse"]
    sparse_vectors: list[dict[str, float]] = []

    for index in range(document_count):
        start = sparse_embeddings.indptr[index]
        end = sparse_embeddings.indptr[index + 1]
        sparse_indices = sparse_embeddings.indices[start:end]
        sparse_values = sparse_embeddings.data[start:end]
        sparse_vectors.append(
            {
                str(token_id): float(value)
                for token_id, value in zip(sparse_indices, sparse_values)
            }
        )

    return EmbeddingResponse(
        dense=[embedding.tolist() for embedding in dense_embeddings],
        sparse=sparse_vectors,
    )


def _encode_embeddings(documents: list[str]) -> EmbeddingResponse:
    """调用 BGE-M3 对文本列表编码，并返回项目现有的向量结构。"""

    if embedding_model is None:
        raise RuntimeError("BGE-M3 模型尚未加载。")

    raw_embeddings = embedding_model.encode_documents(documents)
    return _convert_embedding_result(raw_embeddings, len(documents))


def _get_max_documents() -> int | None:
    """读取单次请求允许的最大文档数，未配置时不额外限制文档数量。"""

    value = os.getenv("RERANKER_MAX_DOCUMENTS")
    if value is None or not value.strip():
        return None

    return _get_positive_integer_environment("RERANKER_MAX_DOCUMENTS", 128)


def _validate_request(request: RerankRequest) -> None:
    """检查查询和文档内容，避免空白文本进入模型推理流程。"""

    if not request.query.strip():
        raise HTTPException(status_code=422, detail="query 不能是空白文本。")

    for index, document in enumerate(request.documents):
        if not document.strip():
            raise HTTPException(
                status_code=422,
                detail=f"documents[{index}] 不能是空白文本。",
            )


def _normalize_scores(raw_scores: Any, expected_count: int) -> list[float]:
    """将 FlagEmbedding 返回的标量或数组分数转换为标准 Python 浮点列表。"""

    if isinstance(raw_scores, (list, tuple)):
        scores = raw_scores
    else:
        scores = [raw_scores]

    normalized_scores = [float(score) for score in scores]
    if len(normalized_scores) != expected_count:
        raise RuntimeError(
            "reranker 返回的分数数量与输入 documents 数量不一致。"
        )

    return normalized_scores


def _rerank_documents(query: str, documents: list[str]) -> RerankResponse:
    """调用 reranker 模型计算相关性分数，并保持输入文档顺序不变。"""

    if reranker_model is None:
        raise RuntimeError("reranker 模型尚未加载。")

    sentence_pairs = [(query, document) for document in documents]
    raw_scores = reranker_model.compute_score(
        sentence_pairs,
        normalize=True,
    )
    return RerankResponse(
        scores=_normalize_scores(raw_scores, expected_count=len(documents)),
    )


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """在 FastAPI 启动阶段加载两个模型，并在关闭时释放模型引用。"""

    global embedding_model, reranker_model
    embedding_model = _load_embedding_model()
    reranker_model = _load_reranker_model()
    yield
    embedding_model = None
    reranker_model = None


app = FastAPI(
    title="BGE Reranker Service",
    description="提供本地 BGE reranker 模型相关性评分服务。",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check() -> dict[str, str]:
    """返回服务及两个模型的健康状态。"""

    if embedding_model is None or reranker_model is None:
        raise HTTPException(status_code=503, detail="模型尚未全部加载。")

    return {"status": "ok"}


@app.post("/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(request: EmbeddingRequest) -> EmbeddingResponse:
    """接收文本列表，返回 BGE-M3 生成的稠密向量和稀疏向量。"""

    if any(not document.strip() for document in request.embedding_documents):
        raise HTTPException(status_code=422, detail="embedding_documents 不能包含空白文本。")

    try:
        async with inference_lock:
            return _encode_embeddings(request.embedding_documents)
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("BGE-M3 向量生成失败。")
        raise HTTPException(
            status_code=500,
            detail="BGE-M3 向量生成失败，请检查服务日志。",
        ) from error


@app.post("/v1/rerank", response_model=RerankResponse)
async def rerank(request: RerankRequest) -> RerankResponse:
    """接收查询和文档列表，返回与文档顺序对应的归一化相关性分数。"""

    _validate_request(request)
    max_documents = _get_max_documents()
    if max_documents is not None and len(request.documents) > max_documents:
        raise HTTPException(
            status_code=413,
            detail=f"单次最多支持 {max_documents} 个 documents。",
        )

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
