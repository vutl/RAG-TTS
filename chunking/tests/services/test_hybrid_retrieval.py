"""RETRIEVAL_MODE=hybrid: BM25 keyword search fused with dense search by RRF."""
import asyncio

from app.domain import ChunkType, RetrievedChunk
from app.services.retrieval.lexical_index import LexicalIndex, rrf_fuse, tokenize
from app.services.retrieval.retriever_service import RetrieverService, fuse_chunks


def _chunk(pid: str, content: str, *, kind: ChunkType = ChunkType.TEXT, doc: str = "d1") -> RetrievedChunk:
    return RetrievedChunk(
        point_id=pid, chunk_id=pid, document_id=doc, document_name=doc, chunk_type=kind, content=content
    )


CORPUS = [
    _chunk("login", "Đăng nhập hệ thống CLOUDDESK bằng tên tài khoản và mật khẩu"),
    _chunk("lane", "Thêm mới làn nhận diện vào hệ thống"),
    _chunk("lookup", "Màn hình: CheckIn/ CheckOut/ Dashboard khi tra cứu đơn hàng"),
    _chunk("img", "Ảnh hộp thoại chọn màn hình Dashboard", kind=ChunkType.IMAGE),
    _chunk("other_doc", "CheckOut của tài liệu khác", doc="d2"),
]


class _FakeVectors:
    def __init__(self, dense_order, corpus=CORPUS):
        self.dense_order = dense_order
        self.corpus = list(corpus)
        self.list_calls = 0

    async def async_query_workspace(self, *, workspace_collection, query_vector, limit, chunk_types, document_ids):
        by_id = {c.point_id: c for c in self.corpus}
        return [by_id[i] for i in self.dense_order][:limit]

    def list_workspace_chunks(self, collection):
        self.list_calls += 1
        return list(self.corpus)

    def get_collection_info(self, collection):
        return {"points_count": len(self.corpus)}


class _FakeEmbedding:
    async def encode_async(self, texts):
        return [[0.0] for _ in texts]


class _NoRerank:
    def rerank(self, question, texts, top_k):
        return list(range(min(top_k, len(texts))))


def _index(vectors: _FakeVectors) -> LexicalIndex:
    return LexicalIndex(
        list_chunks=vectors.list_workspace_chunks,
        collection_version=lambda c: vectors.get_collection_info(c)["points_count"],
    )


def test_tokenize_lowercases_segments_words_and_drops_punctuation():
    tokens = tokenize("Đăng nhập vào CloudDesk?")
    assert "clouddesk" in tokens
    assert "?" not in tokens
    assert all(t == t.lower() for t in tokens)


def test_rrf_rewards_items_ranked_by_both_lists():
    assert rrf_fuse([["a", "b", "c"], ["c", "a"]], k=60)[:2] == ["a", "c"]


def test_fuse_chunks_keeps_dense_copy_and_adds_keyword_only_hits():
    dense = [_chunk("x", "dense x"), _chunk("y", "dense y")]
    keyword = [_chunk("z", "kw z"), _chunk("x", "kw x")]
    fused = fuse_chunks(dense, keyword)
    assert [c.point_id for c in fused] == ["x", "z", "y"]
    assert fused[0].content == "dense x"


def test_bm25_finds_exact_term_and_honours_type_and_document_filters():
    index = _index(_FakeVectors([]))
    hits = index.search("c1", "checkout", limit=5, chunk_types=[ChunkType.TEXT], document_ids=["d1"])
    assert [c.point_id for c in hits] == ["lookup"]
    with_images = index.search("c1", "dashboard", limit=5, chunk_types=[ChunkType.TEXT, ChunkType.IMAGE])
    assert {c.point_id for c in with_images} == {"lookup", "img"}


def test_index_is_cached_and_rebuilt_when_the_collection_changes():
    vectors = _FakeVectors([])
    index = _index(vectors)
    index.search("c1", "checkin", limit=3)
    index.search("c1", "checkin", limit=3)
    assert vectors.list_calls == 1
    vectors.corpus.append(_chunk("new", "CloudDesk CheckIn mới"))
    assert "new" in {c.point_id for c in index.search("c1", "checkin", limit=3)}
    assert vectors.list_calls == 2


def test_hybrid_mode_lifts_the_keyword_match_into_the_candidates():
    # Dense search puts the login chunk last; BM25 on "clouddesk" puts it first.
    vectors = _FakeVectors(["lane", "lookup", "login"])
    kwargs = dict(embedding_service=_FakeEmbedding(), vector_service=vectors,
                  reranker_service=_NoRerank(), asset_service=None)
    dense = RetrieverService(retrieval_mode="dense", **kwargs)
    hybrid = RetrieverService(retrieval_mode="hybrid", **kwargs)

    def top1(svc):
        result = asyncio.run(svc._candidates("đăng nhập clouddesk", "c1", [ChunkType.TEXT], None, 3))
        return result[0].point_id

    assert top1(dense) == "lane"
    assert top1(hybrid) == "login"
