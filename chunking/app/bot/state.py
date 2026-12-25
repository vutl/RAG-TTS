from typing import List, Tuple, TypedDict

from app.domain import Citation, RetrievalResult, RetrievedImage


class GraphState(TypedDict, total=False):
    question: str
    search_question: str  # rewritten form of a long question (QUERY_REWRITE_MIN_WORDS), or ""
    workspace_id: str
    collections: List[str]
    document_ids: List[str]
    context: str
    retrieval_result: RetrievalResult
    citations: List[Citation]
    image_refs: List[RetrievedImage]
    route_decision: str
    generation: str
    history: List[Tuple[str, str]]
    selected_image_ids: List[str]
    image_base64_map: dict[str, str]  # Mapping display image id -> base64_string
    system_prompt: str  # Nội dung system prompt (chỉ persona, template tự ghép)
