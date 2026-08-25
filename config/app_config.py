"""
导入流程配置管理模块

集中管理所有配置项，支持环境变量覆盖
"""

from dataclasses import dataclass, field
from typing import Set, Optional
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class ImportConfig:
    """导入流程配置"""

    # ==================== 文档处理配置 ====================
    max_content_length: int = 2000  # 切片最大长度
    img_content_length: int = 200  # 图片上下文最大长度
    min_content_length: int = 500  # 合并短内容的最小长度
    overlap_sentences: int = 1  # 句子级切分时的重叠句数
    item_name_chunk_k: int = 3  # 商品名识别时使用的切片数量
    item_name_chunk_size: int = 2500  # 商品名识别时使用的切片内容长度

    image_extensions: Set[str] = field(
        default_factory=lambda: {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
    )

    # ==================== mineru 配置 ====================
    mineru_api_base: str = field(
        default_factory=lambda: os.getenv("MINERU_BASE_URL", "")
    )

    mineru_api_token: str = field(
        default_factory=lambda: os.getenv("MINERU_API_TOKEN", "")
    )

    # ==================== BGE-M3 配置 ====================
    bge_m3_path: str = field(
        default_factory=lambda: os.getenv("BGE_M3_PATH", "")
    )

    bge_device: str = field(
        default_factory=lambda: os.getenv("BGE_DEVICE", "")
    )

    use_fp16: bool = field(
        default_factory=lambda: os.getenv("BGE_FP16", "")
    )

    # ==================== LLM 配置 ====================
    openai_api_base: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_BASE", "")
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    vl_model: str = field(
        default_factory=lambda: os.getenv("VL_MODEL", "")
    )
    item_model: str = field(
        default_factory=lambda: os.getenv("ITEM_MODEL", "")
    )
    default_model: str = field(
        default_factory=lambda: os.getenv("LLM_DEFAULT_MODEL", "")
    )
    default_temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_DEFAULT_TEMPERATURE", "0.1"))
    )

    # ==================== 文本模型 vLLM 配置 ====================
    # 通过 VLLM_ENABLE 控制文本模型是否切换到自部署的 vLLM 服务。
    vllm_enable: bool = field(
        default_factory=lambda: os.getenv("VLLM_ENABLE", "0").strip().lower()
        in {"1", "true", "yes", "y", "on"}
    )
    # 文本模型 vLLM 服务的 OpenAI 兼容接口地址，通常需要以 /v1 结尾。
    text_llm_openai_api_base: str = field(
        default_factory=lambda: os.getenv("TEXT_LLM_OPENAI_API_BASE", "")
    )
    # 文本模型 vLLM 服务的鉴权 Token。
    text_llm_openai_api_key: str = field(
        default_factory=lambda: os.getenv("TEXT_LLM_OPENAI_API_KEY", "")
    )
    # 文本模型 vLLM 服务发布的模型名称，例如 qwen3-8b。
    text_llm_default_model: str = field(
        default_factory=lambda: os.getenv("TEXT_LLM_DEFAULT_MODEL", "")
    )

    # ==================== tavily 配置 ====================
    tavily_base_url: str = field(
        default_factory=lambda: os.getenv("MCP_DASHSCOPE_BASE_URL", "")
    )

    tavily_api_key: str = field(
        default_factory=lambda: os.getenv("MCP_API_KEY", "")
    )

    # ==================== Milvus 配置 ====================
    milvus_url: str = field(
        default_factory=lambda: os.getenv("MILVUS_URL", "")
    )
    # chunks_collection: str = field(
    #     default_factory=lambda: os.getenv("CHUNKS_COLLECTION", "")
    # )
    # item_name_collection: str = field(
    #     default_factory=lambda: os.getenv("ITEM_NAME_COLLECTION", "")
    # )
    tourism_cities_collection: str = field(
        default_factory=lambda: os.getenv("TOURISM_CITIES_COLLECTION", "")
    )
    tourism_chunks_collection: str = field(
        default_factory=lambda: os.getenv("TOURISM_CHUNKS_COLLECTION", "")
    )
    milvus_db_name: str = field(
        default_factory=lambda: os.getenv("MILVUS_DB_NAME", "")
    )

    # ==================== Mongo 配置 ====================
    mongo_url: str = field(
        default_factory = lambda: os.getenv("MONGO_URL", "")
    )

    mongo_db_name: str = field(
        default_factory=lambda: os.getenv("MONGO_DB_NAME", "")
    )

    # ==================== MinIO 配置 ====================
    minio_endpoint: str = field(
        default_factory=lambda: os.getenv("MINIO_ENDPOINT", "")
    )
    minio_access_key: str = field(
        default_factory=lambda: os.getenv("MINIO_ACCESS_KEY", "")
    )
    minio_secret_key: str = field(
        default_factory=lambda: os.getenv("MINIO_SECRET_KEY", "")
    )
    minio_bucket: str = field(
        default_factory=lambda: os.getenv("MINIO_BUCKET_NAME", "")
    )
    minio_secure: bool = False

    minio_img_dir: str = field(
        default_factory=lambda: os.getenv("MINIO_IMG_DIR", "")
    )

    # ==================== 向量配置 ====================
    embedding_dim: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "1024"))
    )
    embedding_batch_size: int = 8

    # ==================== rerank模型配置 ====================
    rerank_model: str = field(
        default_factory=lambda: os.getenv("TEXT_RERANK_MODEL", "")
    )

    rerank_instruct: str = field(
        default_factory=lambda: os.getenv("TEXT_REARANK_INSTRUCT", "")
    )

    # ==================== 前端输出文件地址 ====================
    front_output_dir: str = field(
        default_factory=lambda: os.getenv("FRONT_OUTPUT_DIR", "")
    )

    front_input_dir: str = field(
        default_factory=lambda: os.getenv("FRONT_INPUT_DIR", "")
    )

    # ==================== 速率限制 ====================
    requests_per_minute: int = 15  # 图片总结 API 速率限制

    @classmethod
    def from_env(cls) -> "ImportConfig":
        """从环境变量加载配置"""
        return cls()

    # http://192.168.200.130:9000/
    def get_minio_base_url(self):
        base_protocol = "https://" if self.minio_secure else "http://"
        return base_protocol + f"{self.minio_endpoint}"

    @property
    def city_collection_name(self) -> str:
        """The configured city collection name, whose schema is managed by import."""
        return self.tourism_cities_collection


# ==================== 全局单例 ====================
_config: Optional[ImportConfig] = None


def get_config() -> ImportConfig:
    """获取配置单例"""
    global _config
    if _config is None:
        _config = ImportConfig.from_env()
    return _config
