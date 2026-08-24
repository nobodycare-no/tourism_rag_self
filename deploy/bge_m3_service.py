"""BGE-M3 稠密向量和稀疏向量 HTTP 服务。

启动示例::

    uvicorn bge_m3_service:app --host 127.0.0.1 --port 6006

默认模型目录为 /usr-data/models/BAAI/bge-m3，可通过环境变量
BGE_M3_MODEL_PATH、BGE_DEVICE、BGE_FP16 和 BGE_MAX_BATCH_SIZE 覆盖。
"""

from contextlib import asynccontextmanager
import logging
import os
from asyncio import Lock
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from pymilvus.model.hybrid import BGEM3EmbeddingFunction


logger = logging.getLogger("bge_m3_service")

DEFAULT_MODEL_PATH = "/usr-data/models/BAAI/bge-m3"
embedding_model: BGEM3EmbeddingFunction | None = None
embedding_lock = Lock()


class EmbeddingRequest(BaseModel):
    """定义文本向量化请求的数据结构。"""

    model_config = ConfigDict(extra="forbid")

    embedding_documents: list[str] = Field(
        ...,
        min_length=1,
        description="待生成向量的文本列表。",
    )


class EmbeddingResponse(BaseModel):
    """定义与项目现有工具一致的向量化响应结构。"""

    dense: list[list[float]] = Field(
        ...,
        description="文本对应的稠密向量列表，每个向量维度为 1024。",
    )
    sparse: list[dict[str, float]] = Field(
        ...,
        description="文本对应的稀疏向量列表，键为词元 ID 的字符串形式。",
    )


def _read_bool_environment(name: str, default: bool) -> bool:
    """读取布尔型环境变量，并将常见字符串转换为布尔值。"""

    value = os.getenv(name)
    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _get_model_path() -> str:
    """获取 BGE-M3 模型目录配置。"""

    return os.getenv("BGE_M3_MODEL_PATH", DEFAULT_MODEL_PATH)


def _get_device() -> str:
    """获取推理设备配置，未配置时优先使用可用的第一块 GPU。"""

    configured_device = os.getenv("BGE_DEVICE")
    if configured_device:
        return configured_device

    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _get_max_batch_size() -> int | None:
    """获取可选的单次最大请求文本数量限制。"""

    value = os.getenv("BGE_MAX_BATCH_SIZE")
    if value is None or not value.strip():
        return None

    try:
        batch_size = int(value)
    except ValueError as error:
        raise RuntimeError("环境变量 BGE_MAX_BATCH_SIZE 必须是正整数。") from error

    if batch_size <= 0:
        raise RuntimeError("环境变量 BGE_MAX_BATCH_SIZE 必须是正整数。")

    return batch_size


def _load_embedding_model() -> BGEM3EmbeddingFunction:
    """从本地目录加载 BGE-M3 模型并返回模型实例。"""

    model_path = _get_model_path()
    if not os.path.isdir(model_path):
        raise RuntimeError(f"BGE-M3 模型目录不存在：{model_path}")

    device = _get_device()
    use_fp16 = _read_bool_environment("BGE_FP16", default=device.startswith("cuda"))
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


def _convert_embeddings(
    embeddings: dict[str, Any],
    document_count: int,
) -> EmbeddingResponse:
    """将 BGE-M3 的返回值转换为项目现有的 JSON 响应格式。"""

    dense_embeddings = embeddings["dense"]
    sparse_embeddings = embeddings["sparse"]
    processed_sparse: list[dict[str, float]] = []

    for index in range(document_count):
        start = sparse_embeddings.indptr[index]
        end = sparse_embeddings.indptr[index + 1]
        sparse_indices = sparse_embeddings.indices[start:end]
        sparse_values = sparse_embeddings.data[start:end]
        processed_sparse.append(
            {
                str(token_id): float(value)
                for token_id, value in zip(sparse_indices, sparse_values)
            }
        )

    return EmbeddingResponse(
        dense=[embedding.tolist() for embedding in dense_embeddings],
        sparse=processed_sparse,
    )


def _encode_documents(documents: list[str]) -> EmbeddingResponse:
    """调用 BGE-M3 对文本列表进行编码并转换结果。"""

    if embedding_model is None:
        raise RuntimeError("BGE-M3 模型尚未加载。")

    embeddings = embedding_model.encode_documents(documents)
    return _convert_embeddings(embeddings, len(documents))


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """在 FastAPI 启动时加载模型，并在关闭时释放模型引用。"""

    global embedding_model
    embedding_model = _load_embedding_model()
    yield
    embedding_model = None


app = FastAPI(
    title="BGE-M3 Embedding Service",
    description="提供 BGE-M3 稠密向量和稀疏向量生成服务。",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check() -> dict[str, str]:
    """返回服务和模型的健康状态。"""

    if embedding_model is None:
        raise HTTPException(status_code=503, detail="BGE-M3 模型尚未加载。")

    return {"status": "ok"}


@app.post("/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(request: EmbeddingRequest) -> EmbeddingResponse:
    """接收文本列表并返回对应的稠密向量和稀疏向量。"""

    max_batch_size = _get_max_batch_size()
    if max_batch_size is not None and len(request.embedding_documents) > max_batch_size:
        raise HTTPException(
            status_code=413,
            detail=f"单次最多支持 {max_batch_size} 条文本。",
        )

    try:
        async with embedding_lock:
            return _encode_documents(request.embedding_documents)
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("BGE-M3 向量生成失败。")
        raise HTTPException(
            status_code=500,
            detail="BGE-M3 向量生成失败，请检查服务日志。",
        ) from error
