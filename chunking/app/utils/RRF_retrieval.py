import pickle
from pathlib import Path

from pyvi import ViTokenizer
from rank_bm25 import BM25Okapi

from app.domain import ChunkType, RetrievedChunk


class RRFRetriever:
    """Kết hợp vector retrieval + BM25 bằng Reciprocal Rank Fusion."""

    def __init__(self, model_embeddings, vector_service, index_dir="bm25_indexes", k=60):
        self.model_embeddings = model_embeddings
        self.vector_service = vector_service
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(exist_ok=True)
        self.bm25_indexes = {}
        self.k = k

    def _get_index_path(self, collection_name: str) -> Path:
        return self.index_dir / f"{collection_name}_bm25.pkl"

    @staticmethod
    def _tokenize_vietnamese(text: str) -> list[str]:
        tokens = ViTokenizer.tokenize(text.lower().strip())
        return tokens.split()

    def _save_index(self, collection_name: str, bm25_data: dict) -> None:
        index_path = self._get_index_path(collection_name)
        with index_path.open("wb") as file_obj:
            pickle.dump(bm25_data, file_obj)

    def _load_index(self, collection_name: str) -> dict | None:
        index_path = self._get_index_path(collection_name)
        if not index_path.exists():
            return None
        with index_path.open("rb") as file_obj:
            return pickle.load(file_obj)

    def build_and_save_index(self, collection_name: str, force_rebuild: bool = False) -> None:
        if not force_rebuild:
            cached_index = self._load_index(collection_name)
            if cached_index:
                self.bm25_indexes[collection_name] = cached_index
                return

        chunks = self.vector_service.list_workspace_chunks(
            collection_name,
            chunk_types=[ChunkType.TEXT, ChunkType.TABLE, ChunkType.IMAGE],
            limit=10000,
        )
        if not chunks:
            return

        corpus = []
        metadata_list = []
        for chunk in chunks:
            full_text = f"{chunk.title} {chunk.content}".strip()
            corpus.append(self._tokenize_vietnamese(full_text))
            metadata_list.append(
                {
                    "point_id": chunk.point_id,
                    "chunk": chunk,
                }
            )

        bm25_data = {
            "bm25": BM25Okapi(corpus),
            "metadata": metadata_list,
            "corpus": corpus,
        }
        self.bm25_indexes[collection_name] = bm25_data
        self._save_index(collection_name, bm25_data)

    def _bm25_search(self, question: str, collection_name: str, top_k: int) -> dict:
        if collection_name not in self.bm25_indexes:
            cached_index = self._load_index(collection_name)
            if cached_index:
                self.bm25_indexes[collection_name] = cached_index
            else:
                return {}

        bm25_data = self.bm25_indexes[collection_name]
        bm25 = bm25_data["bm25"]
        corpus = bm25_data["corpus"]
        metadata_list = bm25_data["metadata"]
        tokens = self._tokenize_vietnamese(question)
        scores = bm25.get_scores(tokens)
        ranked_indexes = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:top_k]

        return {
            metadata_list[index]["point_id"]: {
                "rank": rank,
                "chunk": metadata_list[index]["chunk"],
            }
            for rank, index in enumerate(ranked_indexes, start=1)
        }

    def _vector_search(
        self,
        question: str,
        collection_name: str,
        top_k: int,
        *,
        chunk_types: list[ChunkType] | None = None,
    ) -> dict:
        question_embedding = self.model_embeddings.encode(question).tolist()
        chunks = self.vector_service.query_workspace(
            workspace_collection=collection_name,
            query_vector=question_embedding,
            limit=top_k,
            chunk_types=chunk_types,
        )

        return {
            chunk.point_id: {
                "rank": rank,
                "chunk": chunk,
                "score": chunk.score,
            }
            for rank, chunk in enumerate(chunks, start=1)
        }

    def _reciprocal_rank_fusion(self, vector_results: dict, bm25_results: dict, top_k: int) -> list:
        fused = {}
        for point_id in set(vector_results) | set(bm25_results):
            vector_rank = vector_results.get(point_id, {}).get("rank", float("inf"))
            bm25_rank = bm25_results.get(point_id, {}).get("rank", float("inf"))
            vector_rrf = 1 / (self.k + vector_rank) if vector_rank != float("inf") else 0.0
            bm25_rrf = 1 / (self.k + bm25_rank) if bm25_rank != float("inf") else 0.0
            chunk = vector_results.get(point_id, bm25_results.get(point_id, {})).get("chunk")
            fused[point_id] = {
                "rrf_score": vector_rrf + bm25_rrf,
                "vector_rank": vector_rank if vector_rank != float("inf") else "-",
                "bm25_rank": bm25_rank if bm25_rank != float("inf") else "-",
                "chunk": chunk,
            }

        return sorted(
            fused.items(),
            key=lambda item: item[1]["rrf_score"],
            reverse=True,
        )[:top_k]

    def retrieve_ranked_list(self, question: str, collection_name: str, top_k: int = 10) -> list:
        vector_results = self._vector_search(question, collection_name, top_k=top_k * 2)
        bm25_results = self._bm25_search(question, collection_name, top_k=top_k * 2)
        return self._reciprocal_rank_fusion(vector_results, bm25_results, top_k)

    def retrieve_relevant_chunks_text(self, question: str, collection_name: str, top_k: int = 5) -> str:
        vector_results = self._vector_search(
            question,
            collection_name,
            top_k=top_k * 2,
            chunk_types=[ChunkType.TEXT, ChunkType.TABLE],
        )
        bm25_results = self._bm25_search(question, collection_name, top_k=top_k * 2)
        ranked_results = self._reciprocal_rank_fusion(vector_results, bm25_results, top_k)

        formatted_chunks = []
        for idx, (_, result) in enumerate(ranked_results, start=1):
            chunk: RetrievedChunk = result["chunk"]
            chunk_text = f"""### CHUNK {idx}
**Tieu de:** {chunk.title if chunk.title else "Khong co tieu de"}
**RRF Score:** {result["rrf_score"]:.4f} (Vector_rank={result["vector_rank"]} | BM25_rank={result["bm25_rank"]})

**Noi dung:**
{chunk.content}
"""
            formatted_chunks.append(chunk_text)

        return "\n\n".join(formatted_chunks)

    def retrieve_relevant_chunks_image(self, question: str, collection_name: str, top_k: int = 3) -> str:
        vector_results = self._vector_search(
            question,
            collection_name,
            top_k=top_k * 2,
            chunk_types=[ChunkType.IMAGE],
        )
        bm25_results = self._bm25_search(question, collection_name, top_k=top_k * 2)
        ranked_results = self._reciprocal_rank_fusion(vector_results, bm25_results, top_k)

        context = ""
        for point_id, result in ranked_results:
            chunk: RetrievedChunk = result["chunk"]
            base64_img = chunk.metadata.get("base64", "")
            if not base64_img:
                continue

            context += (
                f"[TIM THAY ANH - ID:{point_id}]\n"
                f"Nguon file: {chunk.source_file or 'Khong ro'}\n"
                f"RRF Score: {result['rrf_score']:.4f} (Vector_rank={result['vector_rank']} | BM25_rank={result['bm25_rank']})\n"
                f"{chunk.title}: {chunk.content or 'Khong co mo ta'}\n"
                f"[[FULL_BASE64_DATA|ID:{point_id}|{base64_img}]]\n\n"
            )

        return context
