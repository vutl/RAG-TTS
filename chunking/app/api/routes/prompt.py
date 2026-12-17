from fastapi import APIRouter, HTTPException

from app.api.schemas import (
    SystemPromptCreate,
    SystemPromptListResponse,
    SystemPromptResponse,
)
from app.services.prompt.system_prompt_service import get_system_prompt_service

router = APIRouter()


@router.get(
    "/system-prompts",
    response_model=list[SystemPromptListResponse],
    tags=["System Prompts"],
)
async def list_system_prompts():
    """Xem danh sách tất cả system prompts."""
    service = get_system_prompt_service()
    prompts = service.list_all()
    return [
        SystemPromptListResponse(
            id=prompt["id"],
            name=prompt["name"],
            description=prompt["description"],
            created_at=prompt["created_at"],
            is_default=prompt.get("is_default", False),
        )
        for prompt in prompts
    ]


@router.get(
    "/system-prompts/{prompt_id}",
    response_model=SystemPromptResponse,
    tags=["System Prompts"],
)
async def get_system_prompt(prompt_id: str):
    """Xem chi tiết một system prompt theo ID."""
    service = get_system_prompt_service()
    prompt = service.get_by_id(prompt_id)
    if not prompt:
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy system prompt với ID '{prompt_id}'.",
        )
    return prompt


@router.post(
    "/system-prompts",
    response_model=SystemPromptResponse,
    status_code=201,
    tags=["System Prompts"],
)
async def create_system_prompt(data: SystemPromptCreate):
    """
    Tạo system prompt mới.
    - Nếu truyền `id`: dùng luôn, báo lỗi nếu trùng.
    - Nếu không truyền `id`: tự sinh dạng sp_xxxxxxxx.
    - Chỉ cần viết phần persona/hướng dẫn. Template (history, context, question) hệ thống tự ghép.
    """
    service = get_system_prompt_service()
    try:
        return service.create(
            name=data.name,
            description=data.description,
            prompt=data.prompt,
            prompt_id=data.id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.delete("/system-prompts/{prompt_id}", tags=["System Prompts"])
async def delete_system_prompt(prompt_id: str):
    """Xóa system prompt theo ID. Không thể xóa prompt mặc định."""
    service = get_system_prompt_service()
    try:
        service.delete(prompt_id)
        return {"message": f"Đã xóa system prompt '{prompt_id}' thành công."}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
