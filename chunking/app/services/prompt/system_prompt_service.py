import json
import uuid
import logging
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).resolve().parents[3]
_APP_DIR = Path(__file__).resolve().parents[2]
PROMPTS_FILE = _ROOT_DIR / "data" / "system_prompts.json"
BOT_PROMPTS_DIR = _APP_DIR / "bot" / "prompts"


def _load_txt_prompt(filename: str, strip_template: bool = False) -> str:
    path = BOT_PROMPTS_DIR / filename
    if not path.exists():
        logger.warning(f"Không tìm thấy file prompt: {path}")
        return ""

    content = path.read_text(encoding="utf-8").strip()

    if strip_template:
        for marker in ["### LỊCH SỬ TRÒ CHUYỆN", "Lịch sử trò chuyện"]:
            idx = content.find(marker)
            if idx != -1:
                content = content[:idx].rstrip("-\n ").strip()
                break

    return content


def _build_default_prompts() -> List[Dict]:
    return [
        {
            "id": "rag_answer",
            "name": "RAG Answer — CSKH chuyên nghiệp",
            "description": "System prompt mặc định cho RAG: nhân viên CSKH, dựa trên tài liệu nội bộ, hỗ trợ bảng/ảnh.",
            "prompt": _load_txt_prompt("rag_answer.txt", strip_template=True),
            "created_at": "2026-01-01T00:00:00",
            "is_default": True,
        },
        {
            "id": "general",
            "name": "Trợ lý tổng quát",
            "description": "System prompt cho trợ lý AI thân thiện, trả lời mọi chủ đề.",
            "prompt": _load_txt_prompt("general.txt", strip_template=True),
            "created_at": "2026-01-01T00:00:00",
            "is_default": True,
        },
    ]


class SystemPromptService:
    def __init__(self):
        self._prompts: Dict[str, Dict] = {}
        self._load()

    def _load(self):
        if PROMPTS_FILE.exists():
            try:
                with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._prompts = {p["id"]: p for p in data}
                logger.info(f"Loaded {len(self._prompts)} system prompts từ {PROMPTS_FILE}")
                return
            except Exception as e:
                logger.warning(f"Lỗi đọc file system prompts, tạo lại mặc định: {e}")

        self._prompts = {p["id"]: p for p in _build_default_prompts()}
        self._save()
        logger.info(f"Đã tạo {len(self._prompts)} system prompts mặc định.")

    def _save(self):
        PROMPTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(PROMPTS_FILE, "w", encoding="utf-8") as f:
            json.dump(list(self._prompts.values()), f, ensure_ascii=False, indent=2)

    def list_all(self) -> List[Dict]:
        return list(self._prompts.values())

    def get_by_id(self, prompt_id: str) -> Optional[Dict]:
        return self._prompts.get(prompt_id)

    def create(self, name: str, description: str, prompt: str,
               prompt_id: Optional[str] = None) -> Dict:
        if prompt_id:
            new_id = prompt_id.strip()
            if new_id in self._prompts:
                raise ValueError(f"ID '{new_id}' đã tồn tại. Vui lòng chọn ID khác.")
        else:
            new_id = f"sp_{uuid.uuid4().hex[:8]}"
            while new_id in self._prompts:
                new_id = f"sp_{uuid.uuid4().hex[:8]}"

        new_prompt = {
            "id": new_id,
            "name": name,
            "description": description,
            "prompt": prompt,
            "created_at": datetime.now().isoformat(),
            "is_default": False,
        }
        self._prompts[new_id] = new_prompt
        self._save()
        logger.info(f"Tạo system prompt mới: {new_id} - {name}")
        return new_prompt

    def update(self, prompt_id: str, name: Optional[str] = None,
               description: Optional[str] = None, prompt: Optional[str] = None) -> Dict:
        existing = self._prompts.get(prompt_id)
        if not existing:
            raise KeyError(f"Không tìm thấy system prompt với ID '{prompt_id}'.")

        if name is not None:
            existing["name"] = name
        if description is not None:
            existing["description"] = description
        if prompt is not None:
            existing["prompt"] = prompt

        existing["updated_at"] = datetime.now().isoformat()
        self._save()
        logger.info(f"Cập nhật system prompt: {prompt_id}")
        return existing

    def delete(self, prompt_id: str) -> bool:
        existing = self._prompts.get(prompt_id)
        if not existing:
            raise KeyError(f"Không tìm thấy system prompt với ID '{prompt_id}'.")
        if existing.get("is_default"):
            raise ValueError(f"Không thể xóa system prompt mặc định '{prompt_id}'.")

        del self._prompts[prompt_id]
        self._save()
        logger.info(f"Đã xóa system prompt: {prompt_id}")
        return True


_service_instance: Optional[SystemPromptService] = None


def get_system_prompt_service() -> SystemPromptService:
    global _service_instance
    if _service_instance is None:
        _service_instance = SystemPromptService()
    return _service_instance
