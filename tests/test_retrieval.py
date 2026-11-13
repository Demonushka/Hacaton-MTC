"""Нарезка, локальный индекс и разбор ответов Qdrant без сетевых вызовов."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

from config import AppMode, Settings
from consultant import Consultant
from documents import chunk_documents, find_knowledge_base, load_knowledge_documents
from errors import ConfigurationError, LLMError, VectorStoreError
from retrieval import (
    RRF_K,
    bm25_query_tokens,
    bm25_search,
    expand_query,
    filename_tokens,
    reciprocal_rank_fusion,
    Retriever,
    tokenize,
    transliterate,
)
from vector_store import (
    LocalVectorStore,
    StoredChunk,
    VectorHit,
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

    def test_unavailable_store_is_not_an_empty_search(self) -> None:
        retriever = Retriever(_settings(Path(".")), store=_DownStore(), llm=RecordingEmbedder())
        with self.assertRaises(VectorStoreError) as caught:
            retriever.retrieve("солнечные панели")
        self.assertTrue(caught.exception.unavailable)


class AbbreviationQueryTests(unittest.TestCase):
    def test_cyrillic_abbreviation_matches_filename_token(self) -> None:
        catalog = {
            "20-products/22-askue.md": "Облачная платформа учёта электроэнергии",
            "20-products/21-orem.md": "Выход на оптовый рынок электроэнергии под ключ",
            "20-products/23-solar.md": "Солнечные электростанции под ключ",
        }
        askue = expand_query("Что такое АСКУЭ?", catalog)
        orem = expand_query("что такое орэм", catalog)
        plain = expand_query("Как работает солнечная электростанция?", catalog)

        self.assertEqual(transliterate("АСКУЭ"), "askue")
        self.assertEqual(transliterate("ОРЭМ"), "orem")
        self.assertIn("askue", filename_tokens("20-products/22-askue.md"))
        self.assertIn("Облачная платформа учёта электроэнергии", askue)
        self.assertIn("Выход на оптовый рынок", orem)
        self.assertEqual(plain, "Как работает солнечная электростанция?")
        self.assertNotIn("Солнечные", plain)

    def test_filename_abbreviation_promotes_profile_document(self) -> None:
        embedder = _AbbreviationEmbedder()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "knowledge-base.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(
                    "20-products/22-askue.md",
                    "# Облачная платформа учёта электроэнергии\n\nПлатформа собирает показания.",
                )
                archive.writestr(
                    "10-energy/11-price-categories.md",
                    "# Категории\n\nДля шестой категории нужен учёт АСКУЭ.",
                )
            store = LocalVectorStore()
            retriever = Retriever(_settings(root), store=store, llm=embedder)
            retriever.index_knowledge_base(path)
            hits = retriever.retrieve("Что такое АСКУЭ?")
            retriever.retrieve("Как работают тарифы")

        self.assertEqual(
            store.titles()["20-products/22-askue.md"],
            "Облачная платформа учёта электроэнергии",
        )
        self.assertTrue(hits)
        self.assertTrue(hits[0].document.endswith("22-askue.md"))
        self.assertGreaterEqual(hits[0].score or 0, hits[-1].score or 0)
        self.assertTrue(any(hit.document.endswith("11-price-categories.md") for hit in hits))
        self.assertTrue(any("Облачная платформа учёта электроэнергии" in text for text in embedder.inputs))
        self.assertIn("Как работают тарифы", embedder.inputs)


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


class HybridSearchTests(unittest.TestCase):
    def test_disabled_hybrid_matches_vector_search_and_skips_text(self) -> None:
        store = _scripted_store(fail_text=True)
        retriever = Retriever(_hybrid_settings(False), store=store, llm=_FixedEmbedder())
        hits = retriever.retrieve("Что такое АСКУЭ?")

        self.assertEqual([hit.document for hit in hits], ["solar.md", "news.md"])
        self.assertEqual(hits[0].score, 1.0)
        self.assertEqual(store.text_calls, 0)

    def test_text_channel_adds_a_fragment_missed_by_vectors(self) -> None:
        store = _scripted_store(vector_ids=["solar"])
        vector_only = Retriever(_hybrid_settings(False, top_k=2), store=store, llm=_FixedEmbedder())
        hybrid = Retriever(_hybrid_settings(True, top_k=2), store=store, llm=_FixedEmbedder())

        self.assertEqual([hit.document for hit in vector_only.retrieve("Что такое АСКУЭ?")], ["solar.md"])
        self.assertEqual(
            [hit.document for hit in hybrid.retrieve("Что такое АСКУЭ?")],
            ["solar.md", "askue-body.md"],
        )

    def test_rrf_merges_sorts_and_drops_duplicates(self) -> None:
        vector_hits = [
            _fusion_hit("c", "news.md", 0.2),
            _fusion_hit("a", "askue.md", 0.9),
        ]
        text_hits = [
            _fusion_hit("b", "askue-body.md", 4.0),
            _fusion_hit("a", "askue.md", 3.0),
            _fusion_hit("a", "askue.md", 1.0),
        ]
        fused = reciprocal_rank_fusion(vector_hits, text_hits, limit=5)

        self.assertEqual([hit.point_id for hit in fused], ["a", "c", "b"])
        self.assertEqual(len({hit.point_id for hit in fused}), 3)
        self.assertAlmostEqual(fused[0].score, 1 / (RRF_K + 2) + 1 / (RRF_K + 2))
        self.assertAlmostEqual(fused[1].score, 1 / (RRF_K + 1))
        self.assertGreater(fused[0].score, fused[1].score)

    def test_bm25_query_drops_question_words_and_keeps_terms(self) -> None:
        self.assertEqual(bm25_query_tokens("Что такое АСКУЭ?"), ["аскуэ"])
        self.assertEqual(bm25_query_tokens("Что такое ОРЭМ?"), ["орэм"])
        self.assertEqual(bm25_query_tokens("Что такое ГТП?"), ["гтп"])
        self.assertEqual(bm25_query_tokens("Меркурий-230"), ["меркурий", "230"])
        self.assertEqual(
            bm25_query_tokens("Можно ли подключить счётчик?"),
            ["подключить", "счётчик"],
        )
        self.assertEqual(bm25_query_tokens("SMART Metering Telegram"), ["smart", "metering", "telegram"])
        self.assertEqual(tokenize("Что такое АСКУЭ?"), ["что", "такое", "аскуэ"])

    def test_question_words_only_do_not_match_faq_text(self) -> None:
        chunks = [
            StoredChunk(id="faq", document="faq.md", text="Что такое ГТП: группа точек поставки."),
            StoredChunk(id="askue", document="askue.md", text="Платформа АСКУЭ собирает показания."),
        ]
        self.assertEqual(bm25_search("Что такое?", chunks, 5), [])
        self.assertEqual(bm25_search("Что такое АСКУЭ?", chunks, 1)[0].document, "askue.md")

    def test_stopword_query_keeps_the_vector_list(self) -> None:
        store = _scripted_store()
        retriever = Retriever(_hybrid_settings(True), store=store, llm=_FixedEmbedder())
        hits = retriever.retrieve("Что такое?")
        self.assertEqual([hit.document for hit in hits], ["solar.md", "news.md"])
        self.assertEqual(hits[0].score, 1.0)
        self.assertEqual(hits[1].score, 0.99)

    def test_disabled_hybrid_ignores_question_words(self) -> None:
        store = _scripted_store()
        retriever = Retriever(_hybrid_settings(False), store=store, llm=_FixedEmbedder())
        hits = retriever.retrieve("Что такое АСКУЭ?")
        self.assertEqual([hit.document for hit in hits], ["solar.md", "news.md"])
        self.assertEqual([hit.score for hit in hits], [1.0, 0.99])
        self.assertEqual(store.text_calls, 0)

    def test_bm25_finds_russian_words_abbreviations_and_model_codes(self) -> None:
        chunks = _sample_chunks()
        self.assertEqual(bm25_search("АСКУЭ,", chunks, 3)[0].document, "askue.md")
        self.assertEqual(bm25_search("орэм", chunks, 3)[0].document, "orem.md")
        self.assertEqual(bm25_search("Меркурий 230", chunks, 3)[0].document, "mercury.md")
        self.assertEqual(bm25_search("электроэнергии", chunks, 3)[0].document, "askue.md")
        self.assertEqual(bm25_search("SMART Metering", chunks, 3)[0].document, "english.md")
        repeated = bm25_search("учёт", chunks, 5)
        self.assertEqual(repeated[0].document, "repeated.md")
        self.assertEqual(bm25_search("???", chunks, 3), [])
        self.assertEqual(bm25_search("квантовый", chunks, 3), [])

    def test_blank_query_does_not_search(self) -> None:
        store = _scripted_store()
        retriever = Retriever(_hybrid_settings(True), store=store, llm=_ExplodingEmbedder())
        self.assertEqual(retriever.retrieve("   "), [])
        self.assertEqual(store.text_calls, 0)

    def test_text_channel_failure_keeps_the_vector_hits(self) -> None:
        store = _scripted_store(fail_text=True)
        retriever = Retriever(_hybrid_settings(True), store=store, llm=_FixedEmbedder())
        hits = retriever.retrieve("Что такое АСКУЭ?")
        self.assertEqual([hit.document for hit in hits], ["solar.md", "news.md"])
        self.assertEqual(hits[0].score, 1.0)
        self.assertEqual(store.text_calls, 1)

    def test_empty_vector_hits_still_return_text_hits(self) -> None:
        store = _scripted_store(vector_ids=[])
        retriever = Retriever(_hybrid_settings(True, top_k=1), store=store, llm=_FixedEmbedder())
        hits = retriever.retrieve("Что такое АСКУЭ?")
        self.assertEqual([hit.document for hit in hits], ["askue-body.md"])

    def test_reranker_failure_keeps_the_rrf_order(self) -> None:
        store = _scripted_store(vector_ids=["c", "a"])
        settings = _hybrid_settings(True, top_k=3, reranker=True)
        retriever = Retriever(settings, store=store, llm=_FixedEmbedder())
        expected = [hit.document for hit in retriever.retrieve("Что такое АСКУЭ?")]
        vector_only = Retriever(_hybrid_settings(False, top_k=3), store=store, llm=_FixedEmbedder())
        consultant = Consultant(settings, retriever=retriever, llm=_BoomRerank())

        result = consultant.answer("Что такое АСКУЭ?")

        self.assertEqual(expected, ["askue.md", "news.md", "askue-body.md"])
        self.assertNotEqual(expected, [hit.document for hit in vector_only.retrieve("Что такое АСКУЭ?")])
        self.assertEqual([source.document for source in result.sources], expected)

    def test_top_k_limits_the_fused_list(self) -> None:
        chunks = [
            StoredChunk(id=f"id-{index}", document=f"{index}.md", text=f"учёт вариант {index}")
            for index in range(6)
        ]
        store = _ScriptedStore(chunks, vector_ids=[chunk.id for chunk in chunks])
        retriever = Retriever(_hybrid_settings(True, top_k=3), store=store, llm=_FixedEmbedder())
        hits = retriever.retrieve("учёт")
        self.assertEqual(len(hits), 3)
        self.assertEqual(len({hit.document for hit in hits}), 3)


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


class _ScriptedStore:
    def __init__(
        self,
        chunks: list[StoredChunk],
        vector_ids: list[str],
        *,
        fail_text: bool = False,
    ) -> None:
        self.chunks = chunks
        self.vector_ids = vector_ids
        self.fail_text = fail_text
        self.text_calls = 0

    def count(self) -> int:
        return len(self.chunks)

    def titles(self) -> dict[str, str]:
        return {chunk.document: chunk.title for chunk in self.chunks}

    def search(self, vector: list[float], limit: int) -> list[VectorHit]:
        del vector
        by_id = {chunk.id: chunk for chunk in self.chunks}
        hits: list[VectorHit] = []
        for point_id in self.vector_ids:
            chunk = by_id.get(point_id)
            if chunk is None:
                continue
            hits.append(
                VectorHit(
                    document=chunk.document,
                    snippet=chunk.text,
                    score=1.0 - 0.01 * len(hits),
                    title=chunk.title,
                    point_id=chunk.id,
                )
            )
            if len(hits) >= limit:
                break
        return hits

    def iter_texts(self) -> list[StoredChunk]:
        self.text_calls += 1
        if self.fail_text:
            raise VectorStoreError("текстовый индекс недоступен")
        return list(self.chunks)


class _FixedEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def close(self) -> None:
        return None


class _ExplodingEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        del texts
        raise AssertionError("пустой запрос не должен обращаться к эмбеддингам")

    def close(self) -> None:
        return None


class _BoomRerank:
    def rerank(self, query: str, documents: list[str], top_n: int) -> list[int]:
        del query, documents, top_n
        raise LLMError("HTTP 503")

    def complete(self, messages: list[dict[str, str]]) -> str:
        del messages
        return "Ответ после сбоя реранкера."

    def close(self) -> None:
        return None


def _sample_chunks() -> list[StoredChunk]:
    return [
        StoredChunk(
            id="askue",
            document="askue.md",
            text="Для интервального учёта электроэнергии нужен АСКУЭ.",
        ),
        StoredChunk(id="orem", document="orem.md", text="Выход на ОРЭМ под ключ."),
        StoredChunk(
            id="mercury",
            document="mercury.md",
            text="Счётчик Меркурий-230 передаёт показания.",
        ),
        StoredChunk(id="solar", document="solar.md", text="Солнечные панели на крыше."),
        StoredChunk(id="english", document="english.md", text="The site uses smart metering."),
        StoredChunk(id="repeated", document="repeated.md", text="учёт учёт учёт прибор"),
        StoredChunk(id="once", document="once.md", text="учёт прибор прочий текст"),
    ]


def _scripted_store(*, vector_ids: list[str] | None = None, fail_text: bool = False) -> _ScriptedStore:
    chunks = [
        StoredChunk(id="solar", document="solar.md", text="Солнечные панели на крыше склада."),
        StoredChunk(
            id="a",
            document="askue.md",
            text="Облачная платформа собирает показания АСКУЭ каждый час.",
        ),
        StoredChunk(
            id="b",
            document="askue-body.md",
            text="АСКУЭ АСКУЭ АСКУЭ интервальный учёт.",
        ),
        StoredChunk(id="c", document="news.md", text="Новости компании без приборов."),
    ]
    return _ScriptedStore(
        chunks,
        ["solar", "c"] if vector_ids is None else vector_ids,
        fail_text=fail_text,
    )


def _fusion_hit(point_id: str, document: str, score: float) -> VectorHit:
    return VectorHit(document=document, snippet=document, score=score, point_id=point_id)


def _hybrid_settings(enabled: bool, *, top_k: int = 2, reranker: bool = False) -> Settings:
    return replace(
        _settings(Path(".")),
        hybrid_search_enabled=enabled,
        top_k=top_k,
        reranker_model="Qwen/Qwen3-Reranker-8B" if reranker else "",
    )


class _AbbreviationEmbedder:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            self.inputs.append(text)
            if "Облачная платформа" in text:
                vectors.append([0.0, 1.0, 0.1])
            elif "АСКУЭ" in text:
                vectors.append([1.0, 0.0, 0.1])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors

    def close(self) -> None:
        return None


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
        embedding_base_url="http://127.0.0.1:9/v1",
        embedder_api_key="",
        reranker_base_url="",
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
