from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.providers import (
    initialize_metadata_store,
    migrate_legacy_workspace_indexes,
    shutdown_model_services,
)
from app.api.routes import router as api_router

def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app.name,
        description=settings.app.description,
        version=settings.app.version,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.app.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", tags=["General"])
    async def root():
        return {"message": "Chào mừng đến với RAG Chatbot API. Truy cập /docs để xem tài liệu."}

    @app.get("/health", tags=["General"])
    async def health():
        return {"status": "ok"}

    @app.on_event("startup")
    async def startup() -> None:
        initialize_metadata_store()
        migrate_legacy_workspace_indexes()

    @app.on_event("shutdown")
    async def shutdown() -> None:
        shutdown_model_services()

    app.include_router(api_router)
    return app


api_app = create_app()
