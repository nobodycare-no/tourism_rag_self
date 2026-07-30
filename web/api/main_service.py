"""Unified entry point for the import and query services."""

from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse

from web.api.import_service import app as import_app
from web.api.query_service import app as query_app
from web.api.query_service import configure_asyncio_exception_handler


app = FastAPI(
    title="旅游智库 RAG 服务",
    description="统一提供资料导入和检索问答接口",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def configure_runtime():
    await configure_asyncio_exception_handler()


@app.get("/", include_in_schema=False)
async def home():
    html_path = Path(__file__).absolute().parent.parent / "page" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="统一入口页面不存在")
    return FileResponse(html_path)


# Reuse the existing route definitions so the public API paths do not change.
# Each source app also owns its generated documentation routes; copying those
# would expose duplicate /docs and /openapi.json entries on the unified app.
_INTERNAL_ROUTES = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}


def _add_public_routes(source_app):
    app.router.routes.extend(
        route for route in source_app.router.routes
        if getattr(route, "path", None) not in _INTERNAL_ROUTES
    )


_add_public_routes(import_app)
_add_public_routes(query_app)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
