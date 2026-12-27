import re
import logging

from app.bot.state import GraphState
from app.bot.utils import load_prompt
from app.core.config import get_settings
from app.core.llm import LLM_ERROR_MESSAGE, generate_llm_response_async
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

# The text route builds its context with include_images=False, so there is never an image to
# show. Asking for an image directive there made the model write things like "Hiển thị ảnh."
# into the answer, which the voice app then reads aloud.
_IMAGE_DIRECTIVE_HEADER = "### CÂU TRẢ LỜI (chỉ bao gồm phần trả lời cho người dùng và chỉ thị hiển thị ảnh):"
RAG_TEXT_TEMPLATE = RAG_TEMPLATE.replace(
    _IMAGE_DIRECTIVE_HEADER, "### CÂU TRẢ LỜI (chỉ bao gồm phần trả lời cho người dùng):"
)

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

    if get_settings().ROUTER_MODE == "rules":
        decision = rule_route(question)
        logger.info(f"Quyết định định tuyến (rules): {decision}")
        return {"route_decision": decision}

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


_SMALL_TALK = (
    r"(?:(?:xin\s+)?chào|alo|hello|hi|hey|cảm\s+ơn|cám\s+ơn|tạm\s+biệt|bye"
    r"|(?:bạn|em|anh|chị)\s+(?:là\s+ai|tên\s+(?:là\s+)?gì|có\s+khỏe\s+không|làm\s+được\s+gì))\b"
)
_SMALL_TALK_RE = re.compile(r"^\s*" + _SMALL_TALK, re.IGNORECASE)
# Words that add nothing to a greeting ("chào bạn nhé", "cảm ơn anh rất nhiều ạ").
_FILLER = (
    r"\b(?:bạn|em|anh|chị|cô|chú|bác|mình|tôi|trợ\s+lý|mọi\s+người|cả\s+nhà|buổi\s+(?:sáng|trưa|chiều|tối)"
    r"|rất\s+nhiều|nhiều|nhé|nha|nhá|ạ|ơi|à|vậy|thế|hẹn\s+gặp\s+lại)\b"
)
_SMALL_TALK_OR_FILLER_RE = re.compile(rf"\b{_SMALL_TALK}|{_FILLER}", re.IGNORECASE)
_IMAGE_REQUEST_RE = re.compile(
    r"(?:cho\s+(?:tôi|mình|em)\s+xem|hình\s+ảnh|sơ\s+đồ|biểu\s+đồ|bản\s+vẽ|\blogo\b)", re.IGNORECASE
)


def rule_route(question: str) -> str:
    """ROUTER_MODE=rules: general only for short small talk; documents are searched otherwise.

    A question behind a greeting ("alo, nghỉ phép năm bao nhiêu ngày") is a question: at most two
    words may be left once greetings and filler words are taken out ("chào bạn, tôi là Nam")."""
    q = question.strip()
    if _SMALL_TALK_RE.match(q) and len(q.split()) <= 8:
        if len(re.findall(r"\w+", _SMALL_TALK_OR_FILLER_RE.sub(" ", q))) <= 2:
            return "general"
    if _IMAGE_REQUEST_RE.search(q):
        return "rag_with_images"
    return "rag"


REWRITE_TEMPLATE = """Dưới đây là lời một người hỏi, được chép lại từ giọng nói. Lời hỏi có thể dài, kể hoàn cảnh, có lời chào hoặc từ bị nghe nhầm.
Hãy viết lại thành câu hỏi ngắn gọn, rõ ràng, tự đứng được, để tra cứu trong tài liệu.

Quy tắc:
- Tối đa hai câu hỏi, mỗi câu không quá 30 từ.
- Giữ các chi tiết quyết định câu trả lời: đối tượng, loại hợp đồng, con số, thời hạn, điều kiện.
- Giữ đúng hoàn cảnh hiện tại của người hỏi (ví dụ đang mang thai, đang nghỉ ốm, đã ký hợp đồng có thời hạn). Không thêm hoặc đổi tình huống, không thêm năm hay con số không có trong lời hỏi.
- Nếu người hỏi kể một quy định hay việc làm của công ty và hỏi có đúng không, hãy hỏi tài liệu quy định thế nào về đúng vấn đề đó.
- Bỏ lời chào, lời cảm ơn, tên người và chi tiết kể chuyện không cần cho câu trả lời.
- Không trả lời, không giải thích. Chỉ in ra câu hỏi.

Lời hỏi: {question}

Câu hỏi ngắn gọn:"""


async def rewrite_long_question(question: str) -> str:
    """QUERY_REWRITE_MIN_WORDS > 0: a question with at least that many words is rewritten by the
    LLM into one or two short questions; "" when it is not rewritten (short, disabled, LLM error,
    or the rewrite is not shorter). Real callers tell a story before asking; the 7B answer model
    then refused although retrieval had found the right article."""
    min_words = int(get_settings().QUERY_REWRITE_MIN_WORDS)
    n_words = len(question.split())
    if min_words <= 0 or n_words < min_words:
        return ""
    rewritten = (await generate_llm_response_async(REWRITE_TEMPLATE.format(question=question), max_tokens=160)).strip()
    rewritten = rewritten.strip('"“”').strip()
    if not rewritten or rewritten == LLM_ERROR_MESSAGE or len(rewritten.split()) >= n_words:
        return ""
    logger.info("Rewrote a %s-word question: %s", n_words, rewritten)
    return rewritten


def _prompt_question(state: GraphState) -> str:
    """The question shown to the answer model: the rewritten form (with the original words
    under it when QUERY_REWRITE_KEEP_ORIGINAL), or the question as asked."""
    rewritten = state.get("search_question") or ""
    if not rewritten:
        return state["question"]
    if get_settings().QUERY_REWRITE_KEEP_ORIGINAL:
        return f"{rewritten}\n(Nguyên văn lời hỏi: {state['question']})"
    return rewritten


def _text_chunk_types() -> list[ChunkType]:
    """TEXT+TABLE (original); also IMAGE descriptions when TEXT_SEARCH_INCLUDE_IMAGES is on."""
    types = [ChunkType.TEXT, ChunkType.TABLE]
    if get_settings().TEXT_SEARCH_INCLUDE_IMAGES:
        types.append(ChunkType.IMAGE)
    return types


async def retrieve_text_node(state: GraphState) -> GraphState:
    logger.info("--- NODE: Truy xuất văn bản ---")
    return await _retrieve_text(state, top_k=max(1, int(get_settings().TEXT_TOP_K)), max_chars=7000)


async def _retrieve_text(state: GraphState, *, top_k: int, max_chars: int) -> GraphState:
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
    search_question = state.get("search_question")  # already there on a second try
    if search_question is None:
        search_question = await rewrite_long_question(question)
    retrieval_results = []
    for collection in collections:
        try:
            retrieval_result = await retriever_service.retrieve(
                question=search_question or question,
                workspace_collection=collection,
                chunk_types=_text_chunk_types(),
                document_ids=document_ids,
                initial_k=15,
                final_k=top_k,
            )
            if retrieval_result.chunks:
                retrieval_results.append(retrieval_result)
        except Exception as e:
            logger.error(f"Lỗi khi truy xuất văn bản từ '{collection}': {e}")

    combined_result = CONTEXT_BUILDER.merge_results(question, retrieval_results)
    built_context = CONTEXT_BUILDER.build(
        combined_result,
        max_chunks=top_k,
        max_chars=max_chars,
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
        "search_question": search_question,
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


def _format_history(history) -> str:
    formatted_history = ""
    for user_msg, ai_msg in history:
        formatted_history += f"Người dùng: {user_msg}\nTrợ lý: {ai_msg}\n"
    return formatted_history


def build_general_prompt(state: GraphState) -> str:
    formatted_history = _format_history(state["history"])
    persona = state.get("small_talk_system_prompt") or state.get("system_prompt", "")
    return persona + "\n\n" + GENERAL_TEMPLATE.format(
        history=formatted_history if formatted_history else "Chưa có",
        question=state["question"],
    )


def build_rag_prompt(state: GraphState) -> str:
    formatted_history = _format_history(state["history"])
    context = state.get("context", "")
    template = RAG_TEMPLATE if state.get("route_decision") == "rag_with_images" else RAG_TEXT_TEMPLATE
    return state.get("system_prompt", "") + "\n\n" + template.format(
        history=formatted_history if formatted_history else "Không có.",
        context=context if context else "Không có ngữ cảnh nào được tìm thấy.",
        question=_prompt_question(state),
    )


def refusal_match(text: str) -> str:
    """"yes" if the text starts with REFUSAL_TEXT, "maybe" if it is only the beginning of it
    (more words could complete it), else "no"."""
    target = " ".join(get_settings().REFUSAL_TEXT.lower().split())
    text = " ".join(text.lower().split())
    if not target:
        return "no"
    if text.startswith(target):
        return "yes"
    return "maybe" if target.startswith(text) else "no"


def can_retry(state: GraphState) -> bool:
    return bool(state.get("retry_system_prompt") and state.get("context")) and state.get("route_decision") == "rag"


async def retrieve_for_retry(state: GraphState) -> tuple[str, GraphState]:
    """Second try after a refusal: (answer prompt, state update). More passages than the first
    time, and REFUSAL_RETRY_PROMPT_ID as the system prompt."""
    logger.info("Refused: searching again with more passages")
    settings = get_settings()
    found = await _retrieve_text(
        state,
        top_k=max(int(settings.REFUSAL_RETRY_TOP_K), int(settings.TEXT_TOP_K)),
        max_chars=int(settings.REFUSAL_RETRY_MAX_CHARS),
    )
    if not found.get("context"):  # the search failed this time: ask with the first passages
        found = {}
    return build_rag_prompt({**state, **found, "system_prompt": state["retry_system_prompt"]}), found


def parse_display_images(full_response_text: str) -> tuple[str, list[str]]:
    """Split the LLM output into (user-facing text, image ids from [DISPLAY_IMAGES: ...])."""
    display_command_match = re.search(r"\[DISPLAY_IMAGES:\s*(.*?)\]", full_response_text, re.IGNORECASE | re.DOTALL)
    if not display_command_match:
        return full_response_text.strip(), []

    user_facing_text = re.sub(r"\[DISPLAY_IMAGES:\s*.*?\]", "", full_response_text, flags=re.IGNORECASE | re.DOTALL).strip()
    id_string = display_command_match.group(1)
    raw_ids = [id.strip() for id in id_string.split(',') if id.strip() and id.strip().lower() != 'none']

    image_ids_to_display = []
    for raw_id in raw_ids:
        num_match = re.search(r'(\d+)', raw_id.upper().strip())
        if num_match:
            image_ids_to_display.append(f"IMG_{num_match.group(1)}")
    return user_facing_text, image_ids_to_display


async def generate_general_node(state: GraphState):
    """Trả lời thông thường — dùng system_prompt động + GENERAL_TEMPLATE."""
    logger.info("--- NODE: Trả lời thông thường (General) ---")
    response_text = await generate_llm_response_async(build_general_prompt(state))
    return {"generation": response_text}


async def generate_answer_node(state: GraphState) -> GraphState:
    """RAG answer — dùng system_prompt động + RAG_TEMPLATE."""
    logger.info("--- NODE: Tạo câu trả lời RAG ---")
    full_response_text = await generate_llm_response_async(build_rag_prompt(state))
    found: GraphState = {}
    if can_retry(state) and refusal_match(full_response_text) == "yes":
        retry_prompt, found = await retrieve_for_retry(state)
        second = await generate_llm_response_async(retry_prompt)
        if second.strip() and second != LLM_ERROR_MESSAGE:
            full_response_text = second
    user_facing_text, image_ids_to_display = parse_display_images(full_response_text)
    return {**found, "generation": user_facing_text, "selected_image_ids": image_ids_to_display}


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
