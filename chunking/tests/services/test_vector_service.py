import unittest
from unittest.mock import AsyncMock, MagicMock

from app.domain import ChunkType, ParsedChunk
from app.services.vector.qdrant_vector_service import QdrantVectorService
from app.services.vector.vector_mappers import build_points, point_id, validate_upsert_inputs


def _sample_chunk() -> ParsedChunk:
    return ParsedChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        workspace_id="ws-1",
        chunk_type=ChunkType.TEXT,
        title="Title",
        content="Chunk content",
        source_file="source.docx",
        chunk_index=7,
        page_no=3,
        page_start=3,
        page_end=4,
        heading_path=["Section A"],
        image_refs=["img-1"],
        table_refs=["table-1"],
        extra_metadata={
            "keep_me": "yes",
            "base64": "remove",
            "filename": "remove.png",
            "width": 100,
            "table_number": 2,
        },
    )


class VectorServiceBuildPointsTestCase(unittest.TestCase):
    def test_build_points_uses_stable_ids_and_sanitized_payload(self) -> None:
        chunk = _sample_chunk()

        points = build_points(
            chunks=[chunk],
            embeddings=[[0.1, 0.2, 0.3]],
            document_name="report.docx",
            workspace_collection="ws_collection",
        )

        self.assertEqual(len(points), 1)
        point = points[0]
        self.assertEqual(point.id, point_id("doc-1", "chunk-1"))
        self.assertEqual(point.vector, [0.1, 0.2, 0.3])
        self.assertEqual(point.payload["document_name"], "report.docx")
        self.assertEqual(point.payload["collection_name"], "ws_collection")
        self.assertEqual(point.payload["metadata"], {"keep_me": "yes"})

    def test_validate_upsert_inputs_rejects_mismatched_lengths(self) -> None:
        with self.assertRaises(ValueError):
            validate_upsert_inputs(
                chunks=[_sample_chunk()],
                embeddings=[[0.1], [0.2]],
            )


class VectorServiceUpsertTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.service = QdrantVectorService.__new__(QdrantVectorService)
        self.service.client = MagicMock()
        self.service.async_client = MagicMock()
        self.service.async_client.upsert = AsyncMock()
        self.service.ensure_workspace_collection = MagicMock()
        self.service.async_ensure_workspace_collection = AsyncMock()

    def test_sync_upsert_reuses_shared_point_builder(self) -> None:
        chunk = _sample_chunk()

        inserted = self.service.upsert_document_chunks(
            workspace_collection="ws_collection",
            document_name="report.docx",
            chunks=[chunk],
            embeddings=[[0.5, 0.6]],
        )

        self.assertEqual(inserted, 1)
        self.service.ensure_workspace_collection.assert_called_once_with(
            "ws_collection",
            vector_size=2,
        )
        self.service.client.upsert.assert_called_once()
        points = self.service.client.upsert.call_args.kwargs["points"]
        self.assertEqual(points[0].payload["metadata"], {"keep_me": "yes"})

    async def test_async_upsert_reuses_shared_point_builder(self) -> None:
        chunk = _sample_chunk()

        inserted = await self.service.async_upsert_document_chunks(
            workspace_collection="ws_collection",
            document_name="report.docx",
            chunks=[chunk],
            embeddings=[[0.7, 0.8, 0.9]],
        )

        self.assertEqual(inserted, 1)
        self.service.async_ensure_workspace_collection.assert_awaited_once_with(
            "ws_collection",
            vector_size=3,
        )
        self.service.async_client.upsert.assert_awaited_once()
        points = self.service.async_client.upsert.call_args.kwargs["points"]
        self.assertEqual(points[0].payload["metadata"], {"keep_me": "yes"})


if __name__ == "__main__":
    unittest.main()
