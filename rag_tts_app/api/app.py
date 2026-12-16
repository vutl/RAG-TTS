from __future__ import annotations

from pathlib import Path
import time

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from rag_tts_app.api.dependencies import get_app_settings, get_rag_tts_service, get_streaming_asr_engine
from rag_tts_app.api.routers.asr import router as asr_router
from rag_tts_app.api.routers.pipeline_stream import router as pipeline_stream_router
from rag_tts_app.api.routers.rag import router as rag_router
from rag_tts_app.api.routers.rag_tts import router as rag_tts_router
from rag_tts_app.api.routers.realtime import router as realtime_router
from rag_tts_app.api.routers.tts import router as tts_router


settings = get_app_settings()
app = FastAPI(title=settings.app_name)

web_dir = Path(__file__).resolve().parents[1] / "web"
static_dir = web_dir / "static"
templates = Jinja2Templates(directory=str(web_dir / "templates"))
Path(settings.output_dir).mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
app.mount("/outputs", StaticFiles(directory=str(settings.output_dir)), name="outputs")


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/ui", status_code=307)


@app.get("/ui", include_in_schema=False, response_class=HTMLResponse)
def ui_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "api_prefix": settings.api_prefix,
            "default_workspace_id": settings.workspace_id,
            "static_version": int(time.time()),
        },
    )


@app.get("/ui/live", include_in_schema=False, response_class=HTMLResponse)
def live_page(request: Request) -> HTMLResponse:
    """Hands-free voice mode: streaming ASR + barge-in over one WebSocket."""
    return templates.TemplateResponse(
        request,
        "live.html",
        {
            "api_prefix": settings.api_prefix,
            "default_workspace_id": settings.workspace_id,
            "static_version": int(time.time()),
        },
    )


app.include_router(realtime_router, prefix=settings.api_prefix)
app.include_router(asr_router, prefix=settings.api_prefix)
app.include_router(pipeline_stream_router, prefix=settings.api_prefix)
app.include_router(rag_router, prefix=settings.api_prefix)
app.include_router(tts_router, prefix=settings.api_prefix)
app.include_router(rag_tts_router, prefix=settings.api_prefix)


@app.on_event("startup")
def preload_runtime() -> None:
    service = get_rag_tts_service()
    if settings.preload_tts:
        service.initialize()
    if settings.preload_asr:
        service.initialize_asr()
    if settings.preload_streaming_asr:
        get_streaming_asr_engine().initialize()
