# 旅游智库 RAG 系统

一个面向旅游目的地咨询的检索增强生成（RAG）系统。系统支持旅游资料导入、文档切分、向量化、Milvus 混合检索、可选网络检索、结果融合、重排序和大模型回答。

## 功能概览

- 支持 Markdown、PDF 等旅游资料导入。
- 使用 MinerU 处理 PDF，生成 Markdown 和图片相关内容。
- 使用 BGE-M3 生成稠密向量和稀疏向量。
- 使用 Milvus 保存知识切片和城市向量，并进行混合检索。
- 支持城市识别、向量检索、HyDE 扩展检索、网络检索、RRF 融合和重排序。
- 使用 MongoDB 保存会话历史。
- 使用 MinIO 保存原始文件和相关对象。
- 前端提供资料导入页面和流式问答页面。
- 导入和检索过程支持阶段进度展示。

## 系统结构

```text
web/api/main_service.py          统一服务入口，默认端口 8001
web/api/import_service.py        导入 API 路由
web/api/query_service.py         检索 API 路由
web/page/index.html              统一工作台入口
web/page/import.html             资料导入页面
web/page/chat.html               检索问答页面

processor/import_processor/      资料导入 LangGraph 工作流
processor/query_processor/       检索问答 LangGraph 工作流
utils/                           Milvus、MongoDB、MinIO、SSE 等工具
config/app_config.py             环境变量配置
```

## 运行依赖

运行前需要准备以下服务和资源：

- Python 3.11
- Milvus
- MongoDB
- MinIO
- 可访问的 LLM API
- BGE-M3 模型
- MinerU 服务或本地运行环境
- 可选的网络搜索 MCP 服务

GPU 推理建议安装与本机 CUDA 版本匹配的 PyTorch。BGE-M3 和 MinerU 的安装方式应以对应项目的官方文档为准。

## 配置

复制 `.env.example` 为 `.env`，然后根据本机环境填写配置。至少需要配置：

```dotenv
MILVUS_URL=http://localhost:19530
MILVUS_DB_NAME=tourism_vector_db
TOURISM_CHUNKS_COLLECTION=tourism_chunks
TOURISM_CITIES_COLLECTION=tourism_cities

MONGO_URL=mongodb://localhost:27017
MONGO_DB_NAME=tourism_rag

MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=tourism

OPENAI_API_BASE=https://your-llm-endpoint/v1
OPENAI_API_KEY=your-api-key
BGE_M3_PATH=D:/models/bge-m3
BGE_DEVICE=cuda:0
```

不要将真实 API 密钥、数据库密码或本地模型路径提交到仓库。

## 启动服务

推荐只启动统一服务：

```bash
python -m web.api.main_service
```

启动后访问统一工作台：

- 工作台：`http://127.0.0.1:8001/`

工作台内可以切换知识导入和检索问答。原来的页面地址仍然保留，可直接访问 `/import.html` 或 `/chat.html`。

也可以直接使用 Uvicorn：

```bash
uvicorn web.api.main_service:app --host 127.0.0.1 --port 8001
```

## API

### 导入服务

`POST /upload`

以 `multipart/form-data` 上传一个或多个文件。接口返回每个文件对应的 `task_ids`，导入流程在后台执行。

`GET /status/{task_id}`

查询单个导入任务的状态、已完成阶段和正在执行阶段。

### 检索服务

`POST /query`

请求示例：

```json
{
  "query": "成都适合怎么玩？",
  "session_id": "tourism-session-1",
  "is_stream": true
}
```

流式请求返回 `session_id`，随后通过 `GET /stream/{session_id}` 接收进度、回答增量和最终结果。

其他接口：

- `GET /history/{session_id}`：读取会话历史。
- `DELETE /history/{session_id}`：清空会话历史。
- `GET /health`：健康检查。

## 导入与检索流程

导入流程大致为：

```text
上传文件
  -> 文件解析
  -> PDF 转 Markdown
  -> 图片处理
  -> 文档切分
  -> 城市识别
  -> BGE-M3 向量化
  -> 写入 Milvus
```

检索流程大致为：

```text
用户问题
  -> 城市识别与确认
  -> 向量检索 / HyDE 检索
  -> 可选网络检索
  -> RRF 结果融合
  -> 重排序
  -> LLM 生成回答
```

## 数据说明

城市集合使用规范化后的 `city` 字段作为主键，并通过 `upsert` 写入。相同城市重复导入时会更新已有记录，不会生成重复城市。首次使用新的城市 schema 前，需要删除旧的城市集合，让导入流程按当前 schema 使用原集合名重建。

导入任务状态目前保存在进程内存中，适合单进程部署。多进程或多实例部署时，应改用 Redis、数据库或专用任务队列保存任务状态。

## 常见问题

### Milvus 提示 database not found

应用启动时会自动创建配置中的数据库并切换到该数据库。请确认 Milvus 地址、数据库名和访问权限正确。

### Milvus 提示 index not found 或没有 vector index

导入流程会等待索引创建完成，并对索引尚未就绪进行重试。若集合是旧 schema，建议备份后删除并重新导入，让应用按当前 schema 创建集合。

### 页面没有实时显示进度

确认统一服务已启动，并检查浏览器是否能访问 `http://127.0.0.1:8001/`。检索页面使用 SSE，代理服务器需要允许长连接并关闭响应缓冲。

统一服务启动后，导入和检索共用同一个端口，不需要分别启动两个 API 服务。若在 Windows 下需要停止本地服务，可以根据实际进程号执行：

```powershell
Stop-Process -Id <进程号> -Force
```

统一入口已验证以下页面和接口可正常访问：`/`、`/import.html`、`/chat.html`、`/health`。原有导入、检索接口路径保持不变。

## 开发检查

修改 Python 文件后可以执行：

```bash
python -m py_compile config/app_config.py utils/city_identity.py processor/import_processor/nodes/node_city_name_recognition.py processor/query_processor/nodes/node_city_name_confirm.py web/api/import_service.py web/api/query_service.py
git diff --check
```

## 许可证

当前项目未单独声明开源许可证，使用和发布前请根据项目实际情况补充许可证信息。

