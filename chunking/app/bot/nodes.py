import re
import logging

from app.bot.state import GraphState
from app.bot.utils import load_prompt
from app.core.llm import generate_llm_response_async
from app.core.providers import get_asset_service, get_retriever_service
from app.domain import ChunkType, RetrievalResult
from app.retrieval import ContextBuildResult, ContextBuilder

logger = logging.getLogger(__name__)
CONTEXT_BUILDER = ContextBuilder()


RAG_TEMPLATE = """
### LỊCH SỬ TRÒ CHUYỆN:
{history}

---

### NGỮ CẢNH NỘI BỘ (context):
{context}

---

### CÂU HỎI:
{question}

---

### CÂU TRẢ LỜI (chỉ bao gồm phần trả lời cho người dùng và chỉ thị hiển thị ảnh):
"""

GENERAL_TEMPLATE = """
Lịch sử trò chuyện:
{history}

Câu hỏi mới của người dùng: {question}
Hãy trả lời câu hỏi này một cách tự nhiên.
Câu trả lời của bạn:
"""


async def route_question(state: GraphState) -> GraphState:
    """Router — load cứng router.txt, không bị ảnh hưởng bởi system_prompt."""
    logger.info("--- NODE: Phân loại câu hỏi ---")
    question = state["question"]
    collections = state["collections"]

    if not collections or len(collections) == 0:
        logger.warning("⚠️ Không có collection được chọn. Chuyển sang chế độ general.")
        return {"route_decision": "general"}

    prompt_template = load_prompt("router")
    prompt = prompt_template.format(question=question)

    response_text = await generate_llm_response_async(prompt)
    decision = response_text.strip().lower().replace("`", "")
    
    if decision == "text_rag":
        decision = "rag"
    elif decision == "image_rag":
        decision = "rag_with_images"

    if decision not in ["rag_with_images", "rag", "general"]:
        decision = "rag"
        
    logger.info(f"Quyết định định tuyến: {decision}")
    return {"route_decision": decision}


async def retrieve_text_node(state: GraphState) -> GraphState:
    logger.info("--- NODE: Truy xuất văn bản ---")
    question = state["question"]
    collections = state["collections"]
    document_ids = state.get("document_ids", [])
    if not collections:
        return {
            "retrieval_result": RetrievalResult.empty(question),
            "context": "",
            "citations": [],
            "image_refs": [],
        }

    retriever_service = get_retriever_service()
    retrieval_results = []
    for collection in collections:
        try:
            retrieval_result = await retriever_service.retrieve(
                question=question,
                workspace_collection=collection,
                chunk_types=[ChunkType.TEXT, ChunkType.TABLE],
                document_ids=document_ids,
                initial_k=15,
                final_k=5,
            )
            if retrieval_result.chunks:
                retrieval_results.append(retrieval_result)
        except Exception as e:
            logger.error(f"Lỗi khi truy xuất văn bản từ '{collection}': {e}")

    combined_result = CONTEXT_BUILDER.merge_results(question, retrieval_results)
    built_context = CONTEXT_BUILDER.build(
        combined_result,
        max_chunks=5,
        max_chars=7000,
        include_images=False,
        include_tables=True,
    )
    logger.info("📄 Retrieved %s chunks for text RAG", len(combined_result.chunks))
    return {
        "retrieval_result": combined_result,
        "context": built_context.text,
        "citations": built_context.citations,
        "image_refs": built_context.images,
        "image_base64_map": {},
    }


async def retrieve_image_node(state: GraphState) -> GraphState:
    logger.info("--- NODE: Truy xuất hình ảnh ---")
    question = state["question"]
    collections = state["collections"]
    document_ids = state.get("document_ids", [])
    if not collections:
        empty_result = RetrievalResult.empty(question)
        return {
            "retrieval_result": empty_result,
            "context": "Không tìm thấy hình ảnh phù hợp với yêu cầu của bạn.",
            "citations": [],
            "image_refs": [],
            "image_base64_map": {},
        }

    retriever_service = get_retriever_service()
    retrieval_results = []
    for collection in collections:
        try:
            retrieval_result = await retriever_service.retrieve(
                question=question,
                workspace_collection=collection,
                chunk_types=[ChunkType.IMAGE],
                document_ids=document_ids,
                initial_k=10,
                final_k=3,
            )
            if retrieval_result.chunks:
                retrieval_results.append(retrieval_result)
        except Exception as e:
            logger.error(f"Lỗi khi truy xuất hình ảnh từ '{collection}': {e}")

    combined_result = CONTEXT_BUILDER.merge_results(question, retrieval_results)
    built_context = CONTEXT_BUILDER.build(
        combined_result,
        max_chunks=3,
        max_chars=8000,
        include_images=True,
        include_tables=False,
    )
    image_base64_map = _build_image_base64_map(built_context)
    if not built_context.text:
        built_context = ContextBuildResult(
            text="Không tìm thấy hình ảnh phù hợp với yêu cầu của bạn."
        )
    logger.info("Retrieved %s image chunks for image RAG", len(combined_result.chunks))
    return {
        "retrieval_result": combined_result,
        "context": built_context.text,
        "citations": built_context.citations,
        "image_refs": built_context.images,
        "image_base64_map": image_base64_map,
    }


async def generate_general_node(state: GraphState):
    """Trả lời thông thường — dùng system_prompt động + GENERAL_TEMPLATE."""
    logger.info("--- NODE: Trả lời thông thường (General) ---")
    question = state["question"]
    history = state["history"]
    system_prompt = state.get("system_prompt", "")

    formatted_history = ""
    for user_msg, ai_msg in history:
        formatted_history += f"Người dùng: {user_msg}\nTrợ lý: {ai_msg}\n"

    full_prompt = system_prompt + "\n\n" + GENERAL_TEMPLATE.format(
        history=formatted_history if formatted_history else "Chưa có",
        question=question
    )
    
    response_text = await generate_llm_response_async(full_prompt)
    return {"generation": response_text}


async def generate_answer_node(state: GraphState) -> GraphState:
    """RAG answer — dùng system_prompt động + RAG_TEMPLATE."""
    logger.info("--- NODE: Tạo câu trả lời RAG ---")
    question = state["question"]
    context = state.get("context", "")
    history = state["history"]
    system_prompt = state.get("system_prompt", "")

    formatted_history = ""
    for user_msg, ai_msg in history:
        formatted_history += f"Người dùng: {user_msg}\nTrợ lý: {ai_msg}\n"

    full_prompt = system_prompt + "\n\n" + RAG_TEMPLATE.format(
        history=formatted_history if formatted_history else "Không có.",
        context=context if context else "Không có ngữ cảnh nào được tìm thấy.",
        question=question
    )

    full_response_text = await generate_llm_response_async(full_prompt)

    display_command_match = re.search(r"\[DISPLAY_IMAGES:\s*(.*?)\]", full_response_text, re.IGNORECASE | re.DOTALL)
    
    if display_command_match:
        user_facing_text = re.sub(r"\[DISPLAY_IMAGES:\s*.*?\]", "", full_response_text, flags=re.IGNORECASE | re.DOTALL).strip()
        id_string = display_command_match.group(1)
        raw_ids = [id.strip() for id in id_string.split(',') if id.strip() and id.strip().lower() != 'none']
        
        image_ids_to_display = []
        for raw_id in raw_ids:
            clean_id = raw_id.upper().strip()
            num_match = re.search(r'(\d+)', clean_id)
            if num_match:
                img_id = f"IMG_{num_match.group(1)}"
                image_ids_to_display.append(img_id)
    else:
        user_facing_text = full_response_text.strip()
        image_ids_to_display = []

    return {"generation": user_facing_text, "selected_image_ids": image_ids_to_display}


def decide_next_node(state: GraphState) -> str:
    return state["route_decision"]


def _build_image_base64_map(
    built_context: ContextBuildResult,
) -> dict[str, str]:
    asset_service = get_asset_service()
    image_base64_map: dict[str, str] = {}

    for image in built_context.images:
        document_id = str(image.metadata.get("document_id", "")).strip()
        if not document_id:
            continue

        encoded = asset_service.resolve_image_base64(document_id, image.image_id)
        if not encoded:
            continue

        display_id = built_context.image_display_map.get(
            (document_id, image.image_id),
        )
        if display_id:
            image_base64_map[display_id] = encoded

    return image_base64_map
