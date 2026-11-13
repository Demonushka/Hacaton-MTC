"""Проверки каркаса: контракт сабмита, режимы, история и импорты solution.py."""

from __future__ import annotations

import ast
import os
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import AppMode, Settings, get_settings, load_settings  # noqa: E402
from consultant import NOT_READY_ANSWER, Consultant  # noqa: E402
from dialog import latest_user_text, parse_question  # noqa: E402
from dialog_history import DialogHistory  # noqa: E402
from documents import load_knowledge_documents  # noqa: E402
from leads import LeadStore, build_manager_summary  # noqa: E402
from llm_client import LLMClient, parse_embeddings, parse_message_content, parse_rerank_indices  # noqa: E402
from retrieval import RetrievedChunk  # noqa: E402
from prompts import build_messages  # noqa: E402
from solution import build_rows, main, read_questions, write_submission  # noqa: E402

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
        self.assertIn("не подключён", written)
        self.assertNotIn("\r\n", written)

    def test_csv_writer_uses_lf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.csv"
            write_submission(path, [("1", "ответ")])
            raw = path.read_bytes()
        self.assertNotIn(b"\r\n", raw)
        self.assertTrue(raw.endswith(b"\n"))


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

    def post(self, url: str, headers: dict | None = None, json: dict | None = None):
        self.urls.append(url)
        self.headers.append(headers or {})
        self.payloads.append(json or {})
        if url.endswith("/embeddings"):
            body = {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}
        else:
            body = {"choices": [{"message": {"content": "ответ"}}]}
        return _FakeResponse(body)

    def close(self) -> None:
        return None


class _FakeResponse:
    def __init__(self, body: dict) -> None:
        self.status_code = 200
        self._body = body

    def json(self) -> dict:
        return self._body


def _generation_settings(*, configured: bool) -> Settings:
    return Settings(
        mode=AppMode.DEVELOPMENT,
        data_dir=Path("data"),
        sqlite_path=Path("data/energytool.db"),
        llm_base_url="https://llm.example/v1" if configured else "",
        llm_api_key="cloud-key" if configured else "",
        embedding_base_url="http://127.0.0.1:11434/v1",
        embedder_api_key="ollama",
        reranker_base_url="",
        reranker_api_key="",
        llm_model="cloud-model" if configured else "",
        embedding_model="bge-m3",
        reranker_model="",
        temperature=0.0,
        max_tokens=128,
        max_workers=1,
        top_k=8,
        reranker_top_n=4,
        chunker="common",
        request_timeout_seconds=5.0,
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


if __name__ == "__main__":
    unittest.main()
