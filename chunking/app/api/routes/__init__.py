from fastapi import APIRouter

from app.api.routes.auth import router as auth_router
from app.api.routes.chat import router as chat_router
from app.api.routes.document import router as document_router
from app.api.routes.prompt import router as prompt_router
from app.api.routes.workspace import router as workspace_router

router = APIRouter()
router.include_router(auth_router)
router.include_router(prompt_router)
router.include_router(chat_router)
router.include_router(document_router)
router.include_router(workspace_router)
