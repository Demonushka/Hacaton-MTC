"""Проверки каркаса: контракт сабмита, режимы, история и импорты solution.py."""

from __future__ import annotations

import ast
import csv
import os
import re
import sys
import tempfile
import threading
import time
import unittest
import zipfile

import httpx
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    PLATFORM_EMBEDDING_MODEL,
    AppMode,
    Settings,
    data_dir_was_set,
    get_settings,
    load_settings,
)
from consultant import (  # noqa: E402
    GENERATION_FAILED_ANSWER,
    NOT_READY_ANSWER,
    SEARCH_FAILED_ANSWER,
    ConsultationResult,
    Consultant,
)
from dialog import latest_user_text, parse_question  # noqa: E402
from dialog_history import DialogHistory  # noqa: E402
from documents import find_knowledge_base, load_knowledge_documents  # noqa: E402
from leads import LeadStore, build_manager_summary  # noqa: E402
from llm_client import (  # noqa: E402
    PLATFORM_LIMIT_SECONDS,
    RUN_BUDGET_SECONDS,
    LLMClient,
    parse_embeddings,
    parse_message_content,
    parse_rerank_indices,
)
from errors import LLMError, VectorStoreError  # noqa: E402
from retrieval import Retriever, RetrievedChunk  # noqa: E402
from vector_store import LocalVectorStore  # noqa: E402
from prompts import build_messages  # noqa: E402
from solution import (  # noqa: E402
    build_rows,
    find_questions,
    index_available_knowledge,
    main,
    read_questions,
    write_submission,
)

import scripts.package_submission as package_submission  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.main import create_app  # noqa: E402


class SettingsTests(unittest.TestCase):
    def test_submission_mode_does_not_invent_local_endpoints(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "submission"}, clear=True):
            settings = load_settings(dotenv=False)

        self.assertEqual(settings.mode, AppMode.SUBMISSION)
        self.assertEqual(settings.llm_base_url, "")
        self.assertEqual(settings.embedding_base_url, "")
        self.assertEqual(settings.reranker_base_url, "")
        self.assertEqual(settings.llm_model, "")
        self.assertEqual(settings.vector_store, "local")
        self.assertFalse(settings.llm_configured)

    def test_platform_values_override_development_defaults(self) -> None:
        with patch.dict(
            os.environ,
            {
                "LLM_BASE_URL": "http://platform.internal/v1",
                "LLM_MODEL": "from-env",
                "LLM_API_KEY": "token",
            },
            clear=True,
        ):
            settings = load_settings(dotenv=False)

        self.assertEqual(settings.mode, AppMode.SUBMISSION)
        self.assertEqual(settings.llm_model, "from-env")
        self.assertTrue(settings.llm_configured)

    def test_literal_variable_name_is_treated_as_empty(self) -> None:
        with patch.dict(
            os.environ,
            {"APP_ENV": "submission", "LLM_MODEL": "LLM_MODEL"},
            clear=True,
        ):
            settings = load_settings(dotenv=False)

        self.assertEqual(settings.llm_model, "")

    def test_development_uses_local_defaults(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "development"}, clear=True):
            settings = load_settings(dotenv=False)

        self.assertEqual(settings.llm_base_url, "http://127.0.0.1:11434/v1")
        self.assertEqual(settings.embedding_base_url, "http://127.0.0.1:11434/v1")
        self.assertEqual(settings.embedding_model, "bge-m3")
        self.assertEqual(settings.embedder_api_key, "ollama")
        self.assertEqual(settings.llm_model, "qwen3:4b")
        self.assertEqual(settings.vector_store, "qdrant")
        self.assertEqual(settings.reranker_base_url, "")
        self.assertEqual(settings.reranker_model, "")
        self.assertEqual(settings.max_workers, 4)
        self.assertEqual(settings.request_timeout_seconds, 60.0)

    def test_generative_url_does_not_move_embeddings(self) -> None:
        with patch.dict(
            os.environ,
            {
                "APP_ENV": "development",
                "LLM_BASE_URL": "https://api.groq.com/openai/v1",
                "LLM_MODEL": "cloud-model",
                "LLM_API_KEY": "cloud-key",
            },
            clear=True,
        ):
            settings = load_settings(dotenv=False)

        self.assertEqual(settings.llm_base_url, "https://api.groq.com/openai/v1")
        self.assertEqual(settings.llm_model, "cloud-model")
        self.assertEqual(settings.llm_api_key, "cloud-key")
        self.assertEqual(settings.embedding_base_url, "http://127.0.0.1:11434/v1")
        self.assertEqual(settings.embedding_model, "bge-m3")
        self.assertEqual(settings.embedder_api_key, "ollama")
        self.assertEqual(settings.vector_store, "qdrant")
        self.assertEqual(settings.qdrant_url, "http://127.0.0.1:6333")
        self.assertEqual(settings.reranker_model, "")
        self.assertEqual(settings.reranker_base_url, "")

    def test_submission_embeddings_use_platform_proxy_until_split(self) -> None:
        with patch.dict(
            os.environ,
            {
                "APP_ENV": "submission",
                "LLM_BASE_URL": "http://platform.internal/v1",
                "LLM_MODEL": "qwen",
                "LLM_API_KEY": "token",
                "EMB_MODEL": "baai/bge-m3",
            },
            clear=True,
        ):
            settings = load_settings(dotenv=False)

        self.assertEqual(settings.embedding_base_url, "http://platform.internal/v1")
        self.assertEqual(settings.embedding_model, "baai/bge-m3")
        self.assertEqual(settings.embedder_api_key, "")
        self.assertEqual(settings.reranker_base_url, "http://platform.internal/v1")

    def test_explicit_embedding_url_stays_separate_in_submission(self) -> None:
        with patch.dict(
            os.environ,
            {
                "APP_ENV": "submission",
                "LLM_BASE_URL": "http://platform.internal/v1",
                "EMBEDDING_BASE_URL": "http://embed.internal/v1",
                "EMBEDDER_API_KEY": "embed-token",
                "RERANKER_BASE_URL": "http://rerank.internal/v1",
                "RERANKER_MODEL": "reranker",
            },
            clear=True,
        ):
            settings = load_settings(dotenv=False)

        self.assertEqual(settings.llm_base_url, "http://platform.internal/v1")
        self.assertEqual(settings.embedding_base_url, "http://embed.internal/v1")
        self.assertEqual(settings.embedder_api_key, "embed-token")
        self.assertEqual(settings.reranker_base_url, "http://rerank.internal/v1")
        self.assertEqual(settings.reranker_model, "reranker")
        self.assertEqual(settings.embedding_model, PLATFORM_EMBEDDING_MODEL)

    def test_missing_embedding_model_uses_platform_fallback(self) -> None:
        with patch.dict(
            os.environ,
            {
                "APP_ENV": "submission",
                "LLM_BASE_URL": "http://platform.internal/v1",
                "LLM_MODEL": "qwen",
                "LLM_API_KEY": "token",
                "EMB_MODEL": "",
            },
            clear=True,
        ):
            settings = load_settings(dotenv=False)

        self.assertEqual(settings.embedding_model, "BAAI/bge-m3")
        self.assertEqual(settings.embedding_base_url, "http://platform.internal/v1")
        self.assertNotIn("gsk_", settings.embedding_model)
        self.assertNotIn(settings.llm_api_key, settings.embedding_model)

    def test_data_dir_flag_follows_the_environment(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "submission", "DATA_DIR": "platform_data"}, clear=True):
            self.assertTrue(data_dir_was_set())
            self.assertEqual(load_settings(dotenv=False).data_dir, Path("platform_data"))
        with patch.dict(os.environ, {"APP_ENV": "submission", "DATA_DIR": "DATA_DIR"}, clear=True):
            self.assertFalse(data_dir_was_set())
        with patch.dict(os.environ, {"APP_ENV": "submission"}, clear=True):
            self.assertFalse(data_dir_was_set())
            self.assertEqual(load_settings(dotenv=False).data_dir, Path("data"))

    def test_hybrid_search_stays_off_until_enabled(self) -> None:
        with patch.dict(os.environ, {"APP_ENV": "submission"}, clear=True):
            self.assertFalse(load_settings(dotenv=False).hybrid_search_enabled)
        with patch.dict(
            os.environ,
            {"APP_ENV": "submission", "HYBRID_SEARCH_ENABLED": "false"},
            clear=True,
        ):
            self.assertFalse(load_settings(dotenv=False).hybrid_search_enabled)
        with patch.dict(
            os.environ,
            {"APP_ENV": "submission", "HYBRID_SEARCH_ENABLED": "on"},
            clear=True,
        ):
            self.assertTrue(load_settings(dotenv=False).hybrid_search_enabled)


class DialogTests(unittest.TestCase):
    def test_plain_question_is_one_user_turn(self) -> None:
        turns = parse_question("Нужен учёт по нескольким складам")
        self.assertEqual(latest_user_text(turns), "Нужен учёт по нескольким складам")

    def test_transcript_answers_the_last_user_turn(self) -> None:
        question = "\n".join(
            [
                "Пользователь: Хотим снизить счёт.",
                "Ассистент: Какая у вас задача на объекте?",
                "Пользователь: Понять, с чего начать учёт.",
            ]
        )
        turns = parse_question(question)
        self.assertEqual(len(turns), 3)
        self.assertEqual(latest_user_text(turns), "Понять, с чего начать учёт.")

    def test_prompt_contains_fragments_and_no_placeholder_facts(self) -> None:
        turns = parse_question("Пользователь: Что подойдёт?")
        messages = build_messages(turns, ["Фрагмент из файла продукта."])
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Фрагмент из файла продукта.", messages[1]["content"])
        self.assertNotIn("руб", messages[0]["content"].lower())


class SubmissionContractTests(unittest.TestCase):
    def test_rows_keep_ids_and_collapse_newlines(self) -> None:
        rows = build_rows([("10", "вопрос")], lambda _: "строка\nвторая")
        self.assertEqual(rows, [("10", "строка вторая")])

    def test_parallel_build_rows_keeps_input_order_and_counts_stubs(self) -> None:
        questions = [(str(index), f"вопрос {index}") for index in range(6)]

        def answer(question: str) -> str:
            index = int(question.rsplit(" ", 1)[1])
            if index == 1:
                return SEARCH_FAILED_ANSWER
            time.sleep(0.05 if index % 2 == 0 else 0.0)
            return f"ответ {index}"

        with patch.dict(os.environ, {"MAX_WORKERS": "4"}, clear=False):
            get_settings.cache_clear()
            try:
                with self.assertLogs("solution", level="INFO") as captured:
                    rows = build_rows(questions, answer)
            finally:
                get_settings.cache_clear()

        self.assertEqual(
            rows,
            [
                ("0", "ответ 0"),
                ("1", SEARCH_FAILED_ANSWER),
                ("2", "ответ 2"),
                ("3", "ответ 3"),
                ("4", "ответ 4"),
                ("5", "ответ 5"),
            ],
        )
        self.assertIn("Вопросов с технической заглушкой: 1 из 6", "\n".join(captured.output))

    def test_duplicate_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.csv"
            path.write_text("id,question\n1,a\n1,b\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_questions(path)

    def test_main_writes_submission_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (data / "questions.csv").write_text(
                "id,question\n7,\"Первый вопрос\"\n",
                encoding="utf-8",
            )
            previous = Path.cwd()
            with patch.dict(
                os.environ,
                {"APP_ENV": "submission", "DATA_DIR": "data", "VECTOR_STORE": "local"},
                clear=False,
            ):
                get_settings.cache_clear()
                try:
                    os.chdir(root)
                    main()
                    written = (root / "submission.csv").read_text(encoding="utf-8")
                finally:
                    os.chdir(previous)
                    get_settings.cache_clear()

        self.assertTrue(written.startswith('"id","answer"\n'))
        self.assertIn('"7"', written)
        self.assertIn("техническая ошибка поиска", written)
        self.assertNotIn("ничего не найдено", written)
        self.assertNotIn("\r\n", written)

    def test_platform_archive_is_indexed_before_answers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            with zipfile.ZipFile(data / "knowledge-base.zip", "w") as archive:
                archive.writestr(
                    "20-products/22-askue.md",
                    "# Платформа учёта\n\nПриборы передают показания в облако.",
                )
            settings = _generation_settings(configured=True)
            store = LocalVectorStore()
            retriever = Retriever(settings, store=store, llm=_TinyEmbedder())
            status = index_available_knowledge(retriever, data)
            hits = retriever.retrieve("показания приборов")
            retriever.close()

        self.assertTrue(status.ready)
        self.assertEqual(status.stored, store.count())
        self.assertGreater(store.count(), 0)
        self.assertTrue(hits)
        self.assertTrue(hits[0].document.endswith("22-askue.md"))

    def test_missing_archive_does_not_block_submission(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = Path.cwd()
            settings = _generation_settings(configured=True)
            store = LocalVectorStore()
            retriever = Retriever(settings, store=store, llm=_TinyEmbedder())
            try:
                os.chdir(root)
                status = index_available_knowledge(retriever, root)
            finally:
                os.chdir(previous)
                retriever.close()
        self.assertFalse(status.ready)
        self.assertEqual(store.count(), 0)

    def test_csv_writer_uses_lf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.csv"
            write_submission(path, [("1", "ответ")])
            raw = path.read_bytes()
        self.assertNotIn(b"\r\n", raw)
        self.assertTrue(raw.endswith(b"\n"))

    def test_explicit_data_dir_ignores_files_in_the_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "platform_data"
            data.mkdir()
            _write_questions(root / "questions.csv", "WRONG", "чужой вопрос")
            _write_archive(root / "knowledge-base.zip", "99-decoy/decoy.md", "DECOY_ONLY_FACT")
            _write_questions(data / "questions.csv", "9", "вопрос из DATA_DIR")
            _write_archive(data / "knowledge-base.zip", "20-products/platform.md", "PLATFORM_ONLY_FACT")
            previous = Path.cwd()
            try:
                os.chdir(root)
                questions = find_questions(data, strict=True)
                archive = find_knowledge_base(data, strict=True)
                rows = read_questions(questions)
                expected_archive = (data / "knowledge-base.zip").resolve()
                (data / "questions.csv").unlink()
                (data / "knowledge-base.zip").unlink()
                with self.assertRaises(FileNotFoundError):
                    find_questions(data, strict=True)
                missing = find_knowledge_base(data, strict=True)
            finally:
                os.chdir(previous)

        self.assertEqual(rows, [("9", "вопрос из DATA_DIR")])
        self.assertEqual(archive, expected_archive)
        self.assertIsNone(missing)

    def test_unset_data_dir_still_finds_files_in_the_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = root / "empty"
            empty.mkdir()
            _write_questions(root / "questions.csv", "4", "вопрос из текущего каталога")
            _write_archive(root / "knowledge-base.zip", "10-energy/local.md", "LOCAL_ONLY_FACT")
            previous = Path.cwd()
            try:
                os.chdir(root)
                questions = find_questions(empty, strict=False)
                archive = find_knowledge_base(empty, strict=False)
                rows = read_questions(questions)
                expected_archive = (root / "knowledge-base.zip").resolve()
            finally:
                os.chdir(previous)

        self.assertEqual(rows, [("4", "вопрос из текущего каталога")])
        self.assertEqual(archive, expected_archive)

    def test_solution_csv_uses_only_the_explicit_data_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "platform_data"
            data.mkdir()
            _write_questions(root / "questions.csv", "WRONG", "чужой вопрос")
            _write_questions(data / "questions.csv", "9", "вопрос платформы")
            previous = Path.cwd()
            with patch.dict(
                os.environ,
                {
                    "APP_ENV": "submission",
                    "DATA_DIR": str(data),
                    "VECTOR_STORE": "local",
                    "LLM_BASE_URL": "",
                    "LLM_MODEL": "",
                    "LLM_API_KEY": "",
                },
                clear=False,
            ):
                get_settings.cache_clear()
                try:
                    os.chdir(root)
                    main()
                    written_path = root / "submission.csv"
                    raw = written_path.read_bytes()
                    with written_path.open(encoding="utf-8", newline="") as handle:
                        written = list(csv.DictReader(handle))
                finally:
                    os.chdir(previous)
                    get_settings.cache_clear()

        self.assertEqual([item["id"] for item in written], ["9"])
        self.assertTrue(written[0]["answer"].strip())
        self.assertNotIn("WRONG", raw.decode("utf-8"))
        self.assertTrue(raw.decode("utf-8").startswith('"id","answer"\n'))
        self.assertNotIn(b"\r\n", raw)

    def test_embedding_connection_error_does_not_pretend_search_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            with zipfile.ZipFile(data / "knowledge-base.zip", "w") as archive:
                archive.writestr("20-products/22-askue.md", "# Учёт\n\nПоказания приборов.")
            settings = _generation_settings(configured=True)
            store = LocalVectorStore()
            retriever = Retriever(settings, store=store, llm=_BoomEmbedder())
            llm = _RecordingLLM()
            consultant = Consultant(settings, retriever=retriever, llm=llm)
            status = index_available_knowledge(retriever, data)
            result = consultant.answer("Что такое АСКУЭ?")
            consultant.close()

        self.assertFalse(status.ready)
        self.assertEqual(store.count(), 0)
        self.assertEqual(result.answer, SEARCH_FAILED_ANSWER)
        self.assertIsNone(llm.messages)
        self.assertNotIn("ничего не найдено", result.answer)
        self.assertNotIn("руб", result.answer.lower())

    def test_one_question_failure_keeps_the_rest_and_writes_every_id(self) -> None:
        questions = [
            ("1", "нормальный вопрос"),
            ("2", "поиск-ошибка"),
            ("3", "генерация-ошибка"),
            ("4", "ещё нормальный вопрос"),
        ]
        consultant = Consultant(
            _generation_settings(configured=True),
            retriever=_SelectiveRetriever(),
            llm=_SelectiveLLM(),
        )
        rows = build_rows(questions, lambda question: consultant.answer(question).answer)
        consultant.close()

        self.assertEqual([item_id for item_id, _ in rows], ["1", "2", "3", "4"])
        self.assertEqual(rows[0][1], "Ответ по фрагменту базы.")
        self.assertEqual(rows[1][1], SEARCH_FAILED_ANSWER)
        self.assertEqual(rows[2][1], GENERATION_FAILED_ANSWER)
        self.assertEqual(rows[3][1], 'Ответ с кавычкой "и" запятой, как в CSV.')
        self.assertNotIn("ничего не найдено", rows[1][1])
        self.assertNotEqual(rows[1][1], rows[2][1])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.csv"
            write_submission(path, rows)
            raw = path.read_bytes()
            with path.open(encoding="utf-8", newline="") as handle:
                written = list(csv.DictReader(handle))

        self.assertEqual(raw.decode("utf-8").splitlines()[0], '"id","answer"')
        self.assertNotIn(b"\r\n", raw)
        self.assertEqual(len(written), len(questions))
        self.assertEqual([item["id"] for item in written], ["1", "2", "3", "4"])
        self.assertTrue(all(item["answer"].strip() for item in written))
        self.assertIn('кавычкой "и" запятой', written[3]["answer"])

    def test_submission_survives_a_raised_question_and_matches_input_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (data / "questions.csv").write_text(
                "id,question\n1,первый\n2,сломан\n3,третий\n",
                encoding="utf-8",
            )
            previous = Path.cwd()

            def flaky(self: Consultant, question: str) -> ConsultationResult:
                if "сломан" in question:
                    raise VectorStoreError("сбой поиска", unavailable=True)
                return ConsultationResult(answer="готовый ответ", sources=())

            with patch.dict(
                os.environ,
                {"APP_ENV": "submission", "DATA_DIR": "data", "VECTOR_STORE": "local"},
                clear=False,
            ):
                get_settings.cache_clear()
                try:
                    os.chdir(root)
                    with patch.object(Consultant, "answer", flaky):
                        main()
                    written_path = root / "submission.csv"
                    raw = written_path.read_bytes()
                    with written_path.open(encoding="utf-8", newline="") as handle:
                        written = list(csv.DictReader(handle))
                finally:
                    os.chdir(previous)
                    get_settings.cache_clear()

        self.assertEqual(len(written), 3)
        self.assertEqual([item["id"] for item in written], ["1", "2", "3"])
        self.assertEqual(written[0]["answer"], "готовый ответ")
        self.assertEqual(written[1]["answer"], SEARCH_FAILED_ANSWER)
        self.assertEqual(written[2]["answer"], "готовый ответ")
        self.assertNotIn(b"\r\n", raw)
        self.assertTrue(raw.decode("utf-8").startswith('"id","answer"\n'))


class KnowledgeAndStorageTests(unittest.TestCase):
    def test_loader_reads_markdown_and_skips_other_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "knowledge-base.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("20-products/demo.md", "# Заголовок\nТекст документа")
                archive.writestr("notes.txt", "Короткая заметка")
                archive.writestr("picture.png", b"not-a-document")
            documents = load_knowledge_documents(archive_path)

        self.assertEqual([item.name for item in documents], ["20-products/demo.md", "notes.txt"])
        self.assertIn("Текст документа", documents[0].text)

    def test_history_survives_a_new_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "energytool.db"
            history = DialogHistory(path)
            history.init()
            first = history.create_session()
            history.add_message(first.id, "user", "Первый вопрос")
            second = history.create_session()
            sessions = history.list_sessions()
            self.assertEqual(sessions[1].id, first.id)
            self.assertEqual(history.get_messages(first.id)[0].content, "Первый вопрос")
            self.assertEqual(history.get_messages(second.id), [])

    def test_lead_summary_quotes_the_dialog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "energytool.db"
            history = DialogHistory(path)
            leads = LeadStore(path)
            history.init()
            leads.init()
            session = history.create_session()
            history.add_message(session.id, "user", "Нужен учёт по складам")
            summary = build_manager_summary(
                [(item.role, item.content) for item in history.get_messages(session.id)]
            )
            lead = leads.create(
                session_id=session.id,
                full_name="Иван Иванов",
                phone="000",
                company="Пример",
                summary=summary,
            )

        self.assertIn("Нужен учёт по складам", lead.summary)
        self.assertIn("без сжатия моделью", lead.summary)


class LlmParserTests(unittest.TestCase):
    def test_embeddings_restore_order_by_index(self) -> None:
        payload = {
            "data": [
                {"index": 1, "embedding": [0.5, 0.5]},
                {"index": 0, "embedding": [1.0, 0.0]},
            ]
        }
        self.assertEqual(parse_embeddings(payload, expected=2), [[1.0, 0.0], [0.5, 0.5]])

    def test_rerank_accepts_results_key(self) -> None:
        self.assertEqual(parse_rerank_indices({"results": [{"index": 2}, {"index": 0}]}), [2, 0])

    def test_message_content_joins_text_parts(self) -> None:
        payload = {
            "choices": [
                {"message": {"content": [{"type": "text", "text": "Первая"}, {"type": "text", "text": "вторая"}]}}
            ]
        }
        self.assertEqual(parse_message_content(payload), "Первая\nвторая")


class GenerationTests(unittest.TestCase):
    def test_unconfigured_model_keeps_the_honest_placeholder(self) -> None:
        retriever = _RecordingRetriever()
        llm = _RecordingLLM()
        consultant = Consultant(_generation_settings(configured=False), retriever=retriever, llm=llm)
        result = consultant.answer("Что такое АСКУЭ?")

        self.assertEqual(result.answer, NOT_READY_ANSWER)
        self.assertEqual(retriever.queries, ["Что такое АСКУЭ?"])
        self.assertIsNone(llm.messages)

    def test_answer_uses_fragments_and_dialog_history(self) -> None:
        retriever = _RecordingRetriever()
        llm = _RecordingLLM()
        consultant = Consultant(_generation_settings(configured=True), retriever=retriever, llm=llm)
        question = "\n".join(
            [
                "Пользователь: Нужен учёт электроэнергии.",
                "Ассистент: Для какого объекта?",
                "Пользователь: Для сетевой компании.",
            ]
        )
        result = consultant.answer(question)

        self.assertEqual(retriever.queries, ["Для сетевой компании."])
        self.assertEqual(result.answer, "Платформа собирает показания в облаке МТС.")
        self.assertEqual(result.sources[0].document, "20-products/22-askue.md")
        content = llm.messages[1]["content"]
        self.assertIn("20-products/22-askue.md", content)
        self.assertIn("Платформа учёта в облаке МТС.", content)
        self.assertIn("Ассистент: Для какого объекта?", content)
        self.assertIn("Пользователь: Для сетевой компании.", content)
        self.assertIn("русски", llm.messages[0]["content"])

    def test_generation_failure_does_not_invent_product_facts(self) -> None:
        consultant = Consultant(
            _generation_settings(configured=True),
            retriever=_RecordingRetriever(),
            llm=_FailingLLM(),
        )
        result = consultant.answer("Сколько стоит платформа?")
        self.assertNotIn("руб", result.answer.lower())
        self.assertIn("не буду предполагать", result.answer)
        self.assertEqual(result.answer, GENERATION_FAILED_ANSWER)

    def test_empty_retrieval_is_not_reported_as_a_search_failure(self) -> None:
        llm = _RecordingLLM()
        consultant = Consultant(
            _generation_settings(configured=True),
            retriever=_EmptyRetriever(),
            llm=llm,
        )
        result = consultant.answer("Есть ли такой тариф?")

        self.assertNotEqual(result.answer, SEARCH_FAILED_ANSWER)
        self.assertIsNotNone(llm.messages)
        self.assertIn("ничего не найдено", llm.messages[1]["content"])

    def test_reranker_reorders_fragments_before_generation(self) -> None:
        retriever = _OrderingRetriever()
        llm = _OrderingLLM([2, 0, 1])
        consultant = Consultant(
            _generation_settings(configured=True, reranker=True),
            retriever=retriever,
            llm=llm,
        )
        result = consultant.answer("Что передают приборы?")

        self.assertEqual(retriever.queries, ["Что передают приборы?"])
        self.assertEqual(llm.rerank_calls[0][0], "Что передают приборы?")
        self.assertEqual(
            llm.rerank_calls[0][1],
            ["фрагмент A", "фрагмент B", "фрагмент C"],
        )
        self.assertEqual(llm.rerank_calls[0][2], 2)
        self.assertEqual([source.document for source in result.sources], ["c.md", "a.md"])
        content = llm.messages[1]["content"]
        self.assertLess(content.index("фрагмент C"), content.index("фрагмент A"))
        self.assertNotIn("фрагмент B", content)

    def test_dialog_reranks_the_latest_user_turn(self) -> None:
        llm = _OrderingLLM([1, 0])
        consultant = Consultant(
            _generation_settings(configured=True, reranker=True),
            retriever=_OrderingRetriever(),
            llm=llm,
        )
        consultant.answer(
            "\n".join(
                [
                    "Пользователь: Хотим снизить счёт.",
                    "Ассистент: Какая задача на объекте?",
                    "Пользователь: Как показания помогают складу?",
                ]
            )
        )
        self.assertEqual(llm.rerank_calls[0][0], "Как показания помогают складу?")

    def test_unset_reranker_keeps_vector_order(self) -> None:
        llm = _OrderingLLM([2, 0])
        consultant = Consultant(
            _generation_settings(configured=True, reranker=False),
            retriever=_OrderingRetriever(),
            llm=llm,
        )
        result = consultant.answer("Что передают приборы?")

        self.assertEqual(llm.rerank_calls, [])
        self.assertEqual([source.document for source in result.sources], ["a.md", "b.md", "c.md"])
        content = llm.messages[1]["content"]
        self.assertLess(content.index("фрагмент A"), content.index("фрагмент B"))
        self.assertLess(content.index("фрагмент B"), content.index("фрагмент C"))

    def test_reranker_error_keeps_every_vector_hit(self) -> None:
        llm = _OrderingLLM([2, 0], fail=True)
        consultant = Consultant(
            _generation_settings(configured=True, reranker=True),
            retriever=_OrderingRetriever(),
            llm=llm,
        )
        result = consultant.answer("Что передают приборы?")

        self.assertEqual(result.answer, "Ответ по отобранным фрагментам.")
        self.assertEqual([source.document for source in result.sources], ["a.md", "b.md", "c.md"])
        content = llm.messages[1]["content"]
        self.assertIn("фрагмент A", content)
        self.assertIn("фрагмент B", content)
        self.assertIn("фрагмент C", content)

    def test_rerank_posts_the_documented_endpoint(self) -> None:
        settings = _generation_settings(configured=True, reranker=True)
        client = LLMClient(settings)
        fake = _FakeHttp()
        client._client = fake
        indices = client.rerank("вопрос", ["первый", "второй"], 1)

        self.assertEqual(indices, [1, 0])
        self.assertEqual(fake.urls, ["http://rerank.example/v1/rerank"])
        self.assertNotIn("chat/completions", fake.urls[0])
        self.assertEqual(fake.payloads[0]["model"], "Qwen/Qwen3-Reranker-8B")
        self.assertEqual(fake.payloads[0]["query"], "вопрос")
        self.assertEqual(fake.payloads[0]["documents"], ["первый", "второй"])
        self.assertEqual(fake.payloads[0]["top_n"], 1)
        self.assertEqual(fake.headers[0]["Authorization"], "Bearer rerank-key")

    def test_reranker_top_n_limits_context_without_emptying_it(self) -> None:
        llm = _OrderingLLM([2, 0, 1])
        consultant = Consultant(
            _generation_settings(configured=True, reranker=True, reranker_top_n=1),
            retriever=_OrderingRetriever(),
            llm=llm,
        )
        result = consultant.answer("Что передают приборы?")

        self.assertEqual(llm.rerank_calls[0][2], 1)
        self.assertEqual([source.document for source in result.sources], ["c.md"])
        self.assertIn("фрагмент C", llm.messages[1]["content"])
        self.assertNotIn("фрагмент A", llm.messages[1]["content"])

    def test_invalid_reranker_indices_keep_the_vector_context(self) -> None:
        llm = _OrderingLLM([])
        consultant = Consultant(
            _generation_settings(configured=True, reranker=True),
            retriever=_OrderingRetriever(),
            llm=llm,
        )
        empty = consultant.answer("Что передают приборы?")
        llm.rerank_calls.clear()
        llm._indices = [-1, 99]
        garbage = consultant.answer("Что передают приборы?")

        for result in (empty, garbage):
            self.assertEqual([source.document for source in result.sources], ["a.md", "b.md", "c.md"])
            content = llm.messages[1]["content"]
            self.assertIn("фрагмент A", content)
            self.assertIn("фрагмент B", content)
            self.assertIn("фрагмент C", content)

    def test_reranker_http_and_json_failures_are_bounded(self) -> None:
        settings = _generation_settings(configured=True, reranker=True)
        client = LLMClient(settings)

        server_error = _ScriptedHttp([_HttpResponse(500), _HttpResponse(500), _HttpResponse(503)])
        client._client = server_error
        with patch("llm_client.time.sleep") as slept:
            with self.assertRaises(LLMError) as server_failure:
                client.rerank("вопрос", ["первый", "второй"], 2)
        self.assertEqual(server_error.calls, 2)
        self.assertEqual(slept.call_count, 1)
        self.assertIn("HTTP 500", str(server_failure.exception))

        rejected = _ScriptedHttp([_HttpResponse(400, {"error": "bad"})])
        client._client = rejected
        with patch("llm_client.time.sleep") as slept:
            with self.assertRaises(LLMError) as bad_request:
                client.rerank("вопрос", ["первый", "второй"], 2)
        self.assertEqual(rejected.calls, 1)
        self.assertEqual(slept.call_count, 0)
        self.assertIn("HTTP 400", str(bad_request.exception))

        broken = _ScriptedHttp([_HttpResponse(200, broken=True)])
        client._client = broken
        with self.assertRaises(LLMError) as bad_json:
            client.rerank("вопрос", ["первый", "второй"], 2)
        self.assertEqual(broken.calls, 1)
        self.assertIn("не JSON", str(bad_json.exception))
        self.assertTrue(all(url.endswith("/rerank") for url in broken.urls))

    def test_chat_and_embeddings_use_different_hosts(self) -> None:
        settings = _generation_settings(configured=True)
        client = LLMClient(settings)
        fake = _FakeHttp()
        client._client = fake
        client.complete([{"role": "user", "content": "вопрос"}])
        client.embed(["фрагмент"])

        self.assertEqual(fake.urls[0], "https://llm.example/v1/chat/completions")
        self.assertEqual(fake.urls[1], "http://127.0.0.1:11434/v1/embeddings")
        self.assertEqual(fake.payloads[0]["model"], "cloud-model")
        self.assertEqual(fake.payloads[1]["model"], "bge-m3")
        self.assertEqual(fake.headers[0]["Authorization"], "Bearer cloud-key")
        self.assertEqual(fake.headers[1]["Authorization"], "Bearer ollama")

    def test_rate_limit_waits_then_returns_the_model_answer(self) -> None:
        client = LLMClient(_generation_settings(configured=True))
        client._client = _ScriptedHttp(
            [
                _HttpResponse(429, headers={"Retry-After": "12"}),
                _HttpResponse(200, {"choices": [{"message": {"content": "готовый ответ"}}]}),
            ]
        )
        with patch("llm_client.time.sleep") as slept:
            with self.assertLogs("llm_client", level="INFO") as captured:
                answer = client.complete([{"role": "user", "content": "вопрос"}])

        self.assertEqual(answer, "готовый ответ")
        self.assertEqual(client._client.calls, 2)
        self.assertEqual(slept.call_args.args, (12.0,))
        journal = "\n".join(captured.output)
        self.assertIn("Обращение /chat/completions, попытка 1 из 2", journal)
        self.assertIn("статус 429", journal)
        self.assertIn("Пауза 12.0 с перед повтором /chat/completions", journal)
        self.assertIn("статус 200", journal)

    def test_rate_limit_without_header_uses_the_longer_pauses(self) -> None:
        client = LLMClient(_generation_settings(configured=True))
        client._client = _ScriptedHttp([_HttpResponse(429), _HttpResponse(429), _HttpResponse(429)])
        with patch("llm_client.time.sleep") as slept:
            with self.assertRaises(LLMError) as failure:
                client.complete([{"role": "user", "content": "вопрос"}])

        self.assertEqual(client._client.calls, 2)
        self.assertEqual([call.args[0] for call in slept.call_args_list], [5.0])
        self.assertIn("HTTP 429", str(failure.exception))

    def test_timeout_is_retried_once_and_can_succeed(self) -> None:
        client = LLMClient(_generation_settings(configured=True))
        client._client = _EffectHttp(
            [
                httpx.TimeoutException("timed out"),
                _HttpResponse(200, {"choices": [{"message": {"content": "после таймаута"}}]}),
                _HttpResponse(200, {"choices": [{"message": {"content": "третья попытка не нужна"}}]}),
            ]
        )
        with patch("llm_client.time.sleep") as slept:
            answer = client.complete([{"role": "user", "content": "вопрос"}])

        self.assertEqual(answer, "после таймаута")
        self.assertEqual(client._client.calls, 2)
        self.assertEqual(slept.call_count, 1)

    def test_second_timeout_stops_without_a_third_attempt(self) -> None:
        client = LLMClient(_generation_settings(configured=True))
        client._client = _EffectHttp(
            [
                httpx.TimeoutException("timed out"),
                httpx.TimeoutException("timed out"),
                _HttpResponse(200, {"choices": [{"message": {"content": "лишнее"}}]}),
            ]
        )
        with patch("llm_client.time.sleep"):
            with self.assertRaises(LLMError) as failure:
                client.complete([{"role": "user", "content": "вопрос"}])

        self.assertEqual(client._client.calls, 2)
        self.assertIn("Таймаут", str(failure.exception))

    def test_fast_network_error_is_retried_once(self) -> None:
        client = LLMClient(_generation_settings(configured=True))
        client._client = _EffectHttp([httpx.ConnectError("refused")] * 3)
        with patch("llm_client.time.sleep") as slept:
            with self.assertRaises(LLMError):
                client.complete([{"role": "user", "content": "вопрос"}])

        self.assertEqual(client._client.calls, 2)
        self.assertEqual(slept.call_count, 1)

    def test_conflict_and_auth_errors_are_not_retried(self) -> None:
        client = LLMClient(_generation_settings(configured=True))
        for status in (401, 409):
            scripted = _ScriptedHttp([_HttpResponse(status), _HttpResponse(status)])
            client._client = scripted
            with patch("llm_client.time.sleep") as slept:
                with self.assertRaises(LLMError) as failure:
                    client.complete([{"role": "user", "content": "вопрос"}])
            self.assertEqual(scripted.calls, 1)
            self.assertEqual(slept.call_count, 0)
            self.assertIn(f"HTTP {status}", str(failure.exception))

    def test_exhausted_deadline_does_not_call_the_model(self) -> None:
        client = LLMClient(_generation_settings(configured=True, timeout=90.0))
        client._client = _ScriptedHttp(
            [_HttpResponse(200, {"choices": [{"message": {"content": "не должен вызваться"}}]})]
        )
        client.set_run_deadline(time.monotonic())
        with self.assertRaises(LLMError) as failure:
            client.complete([{"role": "user", "content": "вопрос"}])

        self.assertEqual(client._client.calls, 0)
        self.assertIn("Лимит времени", str(failure.exception))

    def test_deadline_shrinks_the_request_timeout(self) -> None:
        client = LLMClient(_generation_settings(configured=True, timeout=90.0))
        scripted = _ScriptedHttp(
            [_HttpResponse(200, {"choices": [{"message": {"content": "успел"}}]})]
        )
        client._client = scripted
        client.set_run_deadline(time.monotonic() + 20)
        self.assertEqual(client.complete([{"role": "user", "content": "вопрос"}]), "успел")
        self.assertEqual(scripted.calls, 1)
        self.assertGreater(scripted.timeouts[0], 10)
        self.assertLess(scripted.timeouts[0], 20)

    def test_question_budget_skips_a_pause_that_would_not_fit(self) -> None:
        client = LLMClient(_generation_settings(configured=True))
        client._client = _ScriptedHttp([_HttpResponse(429), _HttpResponse(429), _HttpResponse(429)])
        client.begin_question(8)
        with patch("llm_client.time.sleep") as slept:
            with self.assertRaises(LLMError) as failure:
                client.complete([{"role": "user", "content": "вопрос"}])

        self.assertEqual(client._client.calls, 1)
        self.assertEqual(slept.call_count, 0)
        self.assertIn("HTTP 429", str(failure.exception))

    def test_repeated_failures_still_write_every_question(self) -> None:
        settings = _generation_settings(configured=True)
        client = LLMClient(settings)
        scripted = _ScriptedHttp([_HttpResponse(429)] * 9)
        client._client = scripted
        consultant = Consultant(settings, retriever=_EmptyRetriever(), llm=client)
        questions = [("a", "один"), ("b", "два"), ("c", "три")]
        with patch.dict(os.environ, {"MAX_WORKERS": "1"}, clear=False):
            get_settings.cache_clear()
            try:
                with patch("llm_client.time.sleep"):
                    with self.assertLogs("solution", level="INFO") as captured:
                        rows = build_rows(questions, lambda question: consultant.answer(question).answer)
            finally:
                get_settings.cache_clear()
        consultant.close()

        self.assertEqual([item_id for item_id, _ in rows], ["a", "b", "c"])
        self.assertTrue(all(answer == GENERATION_FAILED_ANSWER for _, answer in rows))
        self.assertEqual(scripted.calls, 6)
        journal = "\n".join(captured.output)
        self.assertIn("Вопросов с технической заглушкой: 3 из 3", journal)
        self.assertIn("Вопрос id=a обработан за", journal)
        self.assertIn("Вопрос id=c обработан за", journal)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.csv"
            write_submission(path, rows)
            with path.open(encoding="utf-8", newline="") as handle:
                written = list(csv.DictReader(handle))
        self.assertEqual([item["id"] for item in written], ["a", "b", "c"])
        self.assertTrue(all(item["answer"].strip() for item in written))

    def test_run_budget_leaves_room_before_the_platform_limit(self) -> None:
        self.assertLessEqual(RUN_BUDGET_SECONDS, 1050.0)
        self.assertGreaterEqual(PLATFORM_LIMIT_SECONDS - RUN_BUDGET_SECONDS, 150.0)

    def test_question_deadlines_stay_on_their_own_threads(self) -> None:
        client = LLMClient(_generation_settings(configured=True, timeout=90.0))

        class _Recorder:
            def __init__(self) -> None:
                self.timeouts: list[float | None] = []
                self._lock = threading.Lock()

            def post(
                self,
                url: str,
                headers: dict | None = None,
                json: dict | None = None,
                timeout: float | None = None,
            ):
                del url, headers, json
                with self._lock:
                    self.timeouts.append(timeout)
                return _HttpResponse(200, {"choices": [{"message": {"content": "ok"}}]})

            def close(self) -> None:
                return None

        recorder = _Recorder()
        client._client = recorder
        started = threading.Barrier(2)

        def call(budget: float) -> None:
            client.begin_question(budget)
            started.wait(timeout=2)
            client.complete([{"role": "user", "content": "вопрос"}])
            client.end_question()

        threads = [
            threading.Thread(target=call, args=(50.0,)),
            threading.Thread(target=call, args=(8.0,)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())

        self.assertEqual(len(recorder.timeouts), 2)
        self.assertTrue(any(timeout is not None and timeout < 12 for timeout in recorder.timeouts))
        self.assertTrue(any(timeout is not None and timeout > 30 for timeout in recorder.timeouts))


class _BoomEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        del texts
        raise LLMError("Таймаут или сетевая ошибка при обращении к модели")

    def close(self) -> None:
        return None


class _EmptyRetriever:
    def retrieve(self, query: str) -> list[RetrievedChunk]:
        del query
        return []

    def close(self) -> None:
        return None


class _SelectiveRetriever:
    def retrieve(self, query: str) -> list[RetrievedChunk]:
        if query == "поиск-ошибка":
            raise VectorStoreError("сбой поиска", unavailable=True)
        return [
            RetrievedChunk(
                document="20-products/22-askue.md",
                snippet="Факт из базы.",
                score=0.8,
            )
        ]

    def close(self) -> None:
        return None


class _SelectiveLLM:
    def complete(self, messages: list[dict[str, str]]) -> str:
        content = messages[-1]["content"]
        if "генерация-ошибка" in content:
            raise LLMError("HTTP 500")
        if "ещё нормальный" in content:
            return 'Ответ с кавычкой "и" запятой, как в CSV.'
        return "Ответ по фрагменту базы."

    def close(self) -> None:
        return None


class _OrderingRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        self.queries.append(query)
        return [
            RetrievedChunk(document="a.md", snippet="фрагмент A", score=0.9),
            RetrievedChunk(document="b.md", snippet="фрагмент B", score=0.5),
            RetrievedChunk(document="c.md", snippet="фрагмент C", score=0.1),
        ]

    def close(self) -> None:
        return None


class _OrderingLLM:
    def __init__(self, indices: list[int], *, fail: bool = False) -> None:
        self._indices = indices
        self._fail = fail
        self.rerank_calls: list[tuple[str, list[str], int]] = []
        self.messages: list[dict[str, str]] | None = None

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[int]:
        self.rerank_calls.append((query, list(documents), top_n))
        if self._fail:
            raise LLMError("HTTP 503")
        return list(self._indices)

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        return "Ответ по отобранным фрагментам."

    def close(self) -> None:
        return None


class _TinyEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.2, 0.1] for _ in texts]

    def close(self) -> None:
        return None


class _RecordingRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        self.queries.append(query)
        return [
            RetrievedChunk(
                document="20-products/22-askue.md",
                snippet="Платформа учёта в облаке МТС.",
                score=0.7,
                title="Облачная платформа учёта электроэнергии",
                headings="Что это",
            )
        ]

    def close(self) -> None:
        return None


class _RecordingLLM:
    def __init__(self) -> None:
        self.messages: list[dict[str, str]] | None = None

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        return "Платформа собирает показания в облаке МТС."

    def close(self) -> None:
        return None


class _FailingLLM:
    def complete(self, messages: list[dict[str, str]]) -> str:
        del messages
        from errors import LLMError

        raise LLMError("HTTP 503")

    def close(self) -> None:
        return None


class _FakeHttp:
    def __init__(self) -> None:
        self.urls: list[str] = []
        self.payloads: list[dict] = []
        self.headers: list[dict] = []

    def post(
        self,
        url: str,
        headers: dict | None = None,
        json: dict | None = None,
        timeout: float | None = None,
    ):
        del timeout
        self.urls.append(url)
        self.headers.append(headers or {})
        self.payloads.append(json or {})
        if url.endswith("/embeddings"):
            body = {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}
        elif url.endswith("/rerank"):
            body = {"results": [{"index": 1}, {"index": 0}]}
        else:
            body = {"choices": [{"message": {"content": "ответ"}}]}
        return _FakeResponse(body)

    def close(self) -> None:
        return None


class _ScriptedHttp:
    def __init__(self, responses: list[_HttpResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.urls: list[str] = []
        self.timeouts: list[float | None] = []

    def post(
        self,
        url: str,
        headers: dict | None = None,
        json: dict | None = None,
        timeout: float | None = None,
    ):
        del headers, json
        self.calls += 1
        self.urls.append(url)
        self.timeouts.append(timeout)
        return self._responses.pop(0)

    def close(self) -> None:
        return None


class _HttpResponse:
    def __init__(
        self,
        status: int,
        body: dict | None = None,
        *,
        broken: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status
        self._body = body or {}
        self._broken = broken
        self.headers = headers or {}

    def json(self) -> dict:
        if self._broken:
            raise ValueError("не JSON")
        return self._body


class _EffectHttp:
    def __init__(self, effects: list[object]) -> None:
        self._effects = list(effects)
        self.calls = 0

    def post(
        self,
        url: str,
        headers: dict | None = None,
        json: dict | None = None,
        timeout: float | None = None,
    ):
        del url, headers, json, timeout
        self.calls += 1
        effect = self._effects.pop(0)
        if isinstance(effect, BaseException):
            raise effect
        return effect

    def close(self) -> None:
        return None


class _FakeResponse:
    def __init__(self, body: dict) -> None:
        self.status_code = 200
        self.headers: dict[str, str] = {}
        self._body = body

    def json(self) -> dict:
        return self._body


def _generation_settings(
    *,
    configured: bool,
    reranker: bool = False,
    reranker_top_n: int = 2,
    timeout: float = 5.0,
) -> Settings:
    return Settings(
        mode=AppMode.DEVELOPMENT,
        data_dir=Path("data"),
        sqlite_path=Path("data/energytool.db"),
        llm_base_url="https://llm.example/v1" if configured else "",
        llm_api_key="cloud-key" if configured else "",
        embedding_base_url="http://127.0.0.1:11434/v1",
        embedder_api_key="ollama",
        reranker_base_url="http://rerank.example/v1" if reranker else "",
        reranker_api_key="rerank-key" if reranker else "",
        llm_model="cloud-model" if configured else "",
        embedding_model="bge-m3",
        reranker_model="Qwen/Qwen3-Reranker-8B" if reranker else "",
        temperature=0.0,
        max_tokens=128,
        max_workers=1,
        top_k=8,
        reranker_top_n=reranker_top_n,
        chunker="common",
        request_timeout_seconds=timeout,
        vector_store="qdrant",
        qdrant_url="http://127.0.0.1:6333",
        qdrant_collection="energytool",
        log_level="WARNING",
    )


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        database = str(Path(self._tmp.name) / "api.db")
        self._env = patch.dict(
            os.environ,
            {
                "APP_ENV": "submission",
                "SQLITE_PATH": database,
                "DATA_DIR": self._tmp.name,
                "VECTOR_STORE": "local",
                "LLM_BASE_URL": "",
                "OPENAI_BASE_URL": "",
                "BASE_URL": "",
                "LLM_MODEL": "",
                "GEN_MODEL": "",
                "OPENAI_MODEL": "",
                "LLM_API_KEY": "",
                "OPENAI_API_KEY": "",
            },
            clear=False,
        )
        self._env.start()
        get_settings.cache_clear()
        self.client = TestClient(create_app())
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self._env.stop()
        get_settings.cache_clear()
        self._tmp.cleanup()

    def test_chat_lead_and_history_roundtrip(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["vector_store"], "local")
        self.assertFalse(health.json()["llm_configured"])

        created = self.client.post("/api/sessions")
        self.assertEqual(created.status_code, 200)
        session_id = created.json()["id"]

        reply = self.client.post(
            "/api/chat",
            json={"session_id": session_id, "message": "Нужен учёт по складам", "debug": True},
        )
        self.assertEqual(reply.status_code, 200)
        body = reply.json()
        self.assertEqual(body["debug"]["sources"], [])
        self.assertGreaterEqual(body["debug"]["latency_ms"], 0)
        self.assertIn("не подключён", body["answer"])

        detail = self.client.get(f"/api/sessions/{session_id}")
        self.assertEqual(len(detail.json()["messages"]), 2)

        fresh = self.client.post("/api/sessions")
        self.assertEqual(self.client.get(f"/api/sessions/{session_id}").status_code, 200)
        self.assertNotEqual(fresh.json()["id"], session_id)

        lead = self.client.post(
            "/api/leads",
            json={
                "session_id": session_id,
                "full_name": "Иван Иванов",
                "phone": "000",
                "company": "Пример",
            },
        )
        self.assertEqual(lead.status_code, 200)
        self.assertIn("Нужен учёт по складам", lead.json()["summary"])
        self.assertEqual(self.client.get("/api/sessions/missing").status_code, 404)


class PackagingTests(unittest.TestCase):
    def test_submission_zip_is_flat_and_contains_import_closure(self) -> None:
        closure = _import_closure(ROOT / "solution.py")
        packaged = {Path(name).stem for name in package_submission.SUBMISSION_FILES if name.endswith(".py")}
        self.assertTrue(closure <= packaged)
        self.assertIn("solution", packaged)
        self.assertNotIn("dialog_history", packaged)

        with tempfile.TemporaryDirectory() as tmp:
            archive_path = package_submission.build_zip(Path(tmp) / "submission.zip")
            with zipfile.ZipFile(archive_path) as archive:
                names = archive.namelist()
        self.assertTrue(all("/" not in name and "\\" not in name for name in names))
        self.assertIn("solution.py", names)
        self.assertIn("requirements.txt", names)

    def test_requirements_stay_inside_the_platform_allowlist(self) -> None:
        allowed = _requirement_names(ROOT / "platform" / "allowed-requirements.txt")
        used = _requirement_names(ROOT / "requirements.txt")
        self.assertTrue(used <= allowed)
        self.assertIn("httpx", used)
        self.assertNotIn("qdrant-client", used)


def _requirement_names(path: Path) -> set[str]:
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if not cleaned:
            continue
        name = re.split(r"[<>=!~\[]", cleaned, maxsplit=1)[0].strip().lower()
        if name:
            names.add(name)
    return names


def _import_closure(start: Path) -> set[str]:
    local = {path.stem for path in ROOT.glob("*.py")}
    pending = [start.stem]
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name in seen or name not in local:
            continue
        seen.add(name)
        tree = ast.parse((ROOT / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module.split(".")[0]]
            pending.extend(modules)
    return seen


def _write_questions(path: Path, item_id: str, question: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question"])
        writer.writerow([item_id, question])


def _write_archive(path: Path, name: str, text: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, text)


if __name__ == "__main__":
    unittest.main()
