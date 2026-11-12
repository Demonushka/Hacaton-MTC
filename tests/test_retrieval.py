"""Нарезка, локальный индекс и разбор ответов Qdrant без сетевых вызовов."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from config import AppMode, Settings
from documents import chunk_documents, find_knowledge_base, load_knowledge_documents
from errors import ConfigurationError, VectorStoreError
from retrieval import Retriever
from vector_store import (
    LocalVectorStore,
    parse_count,
    parse_search_hits,
    parse_vector_size,
)


class RecordingEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += len(texts)
        return [_vector(text) for text in texts]

    def close(self) -> None:
        return None


class ChunkTests(unittest.TestCase):
    def test_chunks_keep_heading_and_document(self) -> None:
        documents = _documents("# Учёт\n\n## Тариф\n\nАбзац про тариф.")
        chunks = chunk_documents(documents, chunker="common")
        self.assertEqual(chunks[0].document, "10-energy/demo.md")
        self.assertEqual(chunks[0].category, "10-energy")
        self.assertIn("Учёт / Тариф", chunks[0].headings)
        self.assertIn("Абзац про тариф", chunks[0].text)

    def test_neighboring_windows_overlap(self) -> None:
        body = "а" * 160 + "б" * 80
        documents = _documents(f"# Тема\n\n{body}")
        chunks = chunk_documents(documents, chunker="common", max_chars=80, overlap=20)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertIn(chunks[0].text[-10:], chunks[1].text)
        self.assertTrue(all(chunk.document == "10-energy/demo.md" for chunk in chunks))

    def test_unknown_chunker_is_rejected(self) -> None:
        with self.assertRaises(ConfigurationError):
            chunk_documents(_documents("# Тема\n\nТекст"), chunker="other")


class LocalIndexTests(unittest.TestCase):
    def test_second_index_does_not_duplicate_or_reembed(self) -> None:
        embedder = RecordingEmbedder()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = _archive(root, "# Солнце\n\nСолнечные панели на крыше.")
            store = LocalVectorStore(root / "local-index.json")
            retriever = Retriever(_settings(root), store=store, llm=embedder)
            first = retriever.index_details(archive)
            calls = embedder.calls
            second = retriever.index_details(archive)

        self.assertEqual(first.stored, second.stored)
        self.assertEqual(second.embedded, 0)
        self.assertEqual(second.reused, first.chunks)
        self.assertEqual(embedder.calls, calls)
        self.assertGreater(first.dimension or 0, 0)

    def test_changed_document_replaces_points(self) -> None:
        embedder = RecordingEmbedder()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LocalVectorStore()
            retriever = Retriever(_settings(root), store=store, llm=embedder)
            first = _archive(root, "# Учёт\n\nПервая версия учёта.")
            retriever.index_knowledge_base(first)
            stored = store.count()
            second = _archive(root, "# Учёт\n\nВторая версия учёта, текст другой.")
            report = retriever.index_details(second)

        self.assertEqual(report.stored, stored)
        self.assertGreater(report.embedded, 0)
        self.assertEqual(store.count(), report.chunks)

    def test_search_ranks_the_matching_document(self) -> None:
        embedder = RecordingEmbedder()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = _archive(
                root,
                "# Солнце\n\nСолнечные панели.\n\n# Учёт\n\nПриборы учёта электроэнергии.",
            )
            retriever = Retriever(_settings(root), store=LocalVectorStore(), llm=embedder)
            retriever.index_knowledge_base(archive)
            hits = retriever.retrieve("нужны солнечные панели")
            empty = retriever.retrieve("   ")

        self.assertEqual(empty, [])
        self.assertTrue(hits)
        self.assertLessEqual(len(hits), 2)
        self.assertIn("Солнеч", hits[0].snippet)
        self.assertGreaterEqual(hits[0].score or 0, hits[-1].score or 0)

    def test_unavailable_store_returns_no_hits(self) -> None:
        retriever = Retriever(_settings(Path(".")), store=_DownStore(), llm=RecordingEmbedder())
        self.assertEqual(retriever.retrieve("солнечные панели"), [])


class QdrantParserTests(unittest.TestCase):
    def test_known_payloads_parse(self) -> None:
        self.assertEqual(parse_vector_size({"result": {"config": {"params": {"vectors": {"size": 1024}}}}}), 1024)
        self.assertEqual(parse_count({"result": {"count": 3}}), 3)
        hits = parse_search_hits(
            {
                "result": [
                    {
                        "score": 0.5,
                        "payload": {
                            "document": "20-products/23-solar.md",
                            "text": "панели",
                            "category": "20-products",
                            "headings": "Солнце",
                        },
                    }
                ]
            }
        )
        self.assertEqual(hits[0].document, "20-products/23-solar.md")
        self.assertEqual(hits[0].score, 0.5)

    def test_named_vectors_are_not_guessed(self) -> None:
        payload = {"result": {"config": {"params": {"vectors": {"dense": {"size": 1024}}}}}}
        with self.assertRaises(VectorStoreError):
            parse_vector_size(payload)

    def test_unknown_search_shape_is_rejected(self) -> None:
        with self.assertRaises(VectorStoreError):
            parse_search_hits({"result": {"points": []}})


class RealArchiveTests(unittest.TestCase):
    def test_archive_chunks_stay_linked_to_files(self) -> None:
        archive = find_knowledge_base(Path("data"))
        if archive is None:
            self.skipTest("архив базы не лежит локально")
        documents = load_knowledge_documents(archive)
        chunks = chunk_documents(documents, chunker="common")
        names = {document.name for document in documents}
        self.assertGreaterEqual(len(documents), 1)
        self.assertGreaterEqual(len(chunks), len(documents))
        self.assertTrue(all(chunk.document in names and chunk.text for chunk in chunks))
        self.assertTrue(all(chunk.category for chunk in chunks))


class _DownStore:
    def count(self) -> int:
        raise VectorStoreError("нет соединения", unavailable=True)

    def search(self, vector: list[float], limit: int) -> list[object]:
        del vector, limit
        return []


def _settings(root: Path) -> Settings:
    return Settings(
        mode=AppMode.DEVELOPMENT,
        data_dir=root,
        sqlite_path=root / "energytool.db",
        llm_base_url="http://127.0.0.1:9/v1",
        llm_api_key="test",
        embedder_api_key="",
        reranker_api_key="",
        llm_model="unused",
        embedding_model="bge-m3",
        reranker_model="",
        temperature=0.0,
        max_tokens=128,
        max_workers=1,
        top_k=2,
        reranker_top_n=1,
        chunker="common",
        request_timeout_seconds=5.0,
        vector_store="local",
        qdrant_url="http://127.0.0.1:9",
        qdrant_collection="energytool",
        log_level="WARNING",
    )


def _documents(text: str) -> list:
    from documents import KnowledgeDocument

    return [
        KnowledgeDocument(
            name="10-energy/demo.md",
            text=text,
            category="10-energy",
            title="Тема",
        )
    ]


def _archive(root: Path, text: str) -> Path:
    path = root / "knowledge-base.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("10-energy/demo.md", text)
    return path


def _vector(text: str) -> list[float]:
    folded = text.lower()
    return [
        1.0 if "солнеч" in folded else 0.0,
        1.0 if "учёт" in folded or "учет" in folded else 0.0,
        0.2,
    ]


if __name__ == "__main__":
    unittest.main()
