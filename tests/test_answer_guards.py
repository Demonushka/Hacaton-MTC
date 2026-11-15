"""Правила промпта и адресное дополнение ограничений коммерческих потерь."""

from __future__ import annotations

import unittest

from consultant import Consultant, hold_back_price_total, keep_one_clarifying_item
from prompts import SYSTEM_PROMPT
from retrieval import (
    RetrievedChunk,
    commercial_loss_supplements,
    is_commercial_loss_question,
)
from vector_store import StoredChunk


INDUSTRY = StoredChunk(
    id="industry",
    document="20-products/24-losses.md",
    text=(
        "Поиск коммерческих потерь электроэнергии / Кому подходит / "
        "Не подходит промышленным потребителям\n\n"
        "У промышленного предприятия нет задачи искать хищения у абонентов."
    ),
    title="Поиск коммерческих потерь электроэнергии",
    headings=(
        "Поиск коммерческих потерь электроэнергии / Кому подходит / "
        "Не подходит промышленным потребителям"
    ),
)
SALES = StoredChunk(
    id="sales",
    document="20-products/24-losses.md",
    text=(
        "Поиск коммерческих потерь электроэнергии / Кому подходит / "
        "Не подходит энергосбытовым компаниям\n\n"
        "Исключение возможно, если у сбытовой компании есть сетевые "
        "организации на балансе."
    ),
    title="Поиск коммерческих потерь электроэнергии",
    headings=(
        "Поиск коммерческих потерь электроэнергии / Кому подходит / "
        "Не подходит энергосбытовым компаниям"
    ),
)
GENERAL = "Может ли Energytool выявлять коммерческие потери электроэнергии?"


class PromptGuardTests(unittest.TestCase):
    def test_prompt_checks_market_ranges_without_inventing_prices(self) -> None:
        self.assertIn("Менее 750 кВт", SYSTEM_PROMPT)
        self.assertIn("От 750 кВт до 20 МВт", SYSTEM_PROMPT)
        self.assertIn("От 20 МВт", SYSTEM_PROMPT)
        self.assertIn("не напрямую", SYSTEM_PROMPT)
        self.assertIn("ниже 20 МВт", SYSTEM_PROMPT)
        self.assertIn("1 млн кВт·ч в месяц не является формальным порогом допуска", SYSTEM_PROMPT)
        self.assertNotIn("руб", SYSTEM_PROMPT.lower())

    def test_prompt_rejects_false_precision_and_unconditional_fit(self) -> None:
        self.assertNotIn("Не обещай точную стоимость до обследования", SYSTEM_PROMPT)
        self.assertNotIn("итоговой стоимостью", SYSTEM_PROMPT)
        self.assertNotIn("итоговая стоимость", SYSTEM_PROMPT)
        self.assertIn("точная цифра", SYSTEM_PROMPT)
        self.assertIn("точная стоимость", SYSTEM_PROMPT)
        self.assertIn("точная оценка", SYSTEM_PROMPT)
        self.assertIn("точная сумма", SYSTEM_PROMPT)
        self.assertIn("точный расчёт", SYSTEM_PROMPT)
        self.assertIn("индикативная ставка", SYSTEM_PROMPT)
        self.assertIn("счета за другие периоды", SYSTEM_PROMPT)
        self.assertIn("нумерованным списком", SYSTEM_PROMPT)
        self.assertIn("несколько причин одного явления", SYSTEM_PROMPT)
        self.assertIn("итоговая цифра", SYSTEM_PROMPT)
        self.assertIn("смета", SYSTEM_PROMPT)
        self.assertIn("около N млн", SYSTEM_PROMPT)
        self.assertIn("предварительная оценка", SYSTEM_PROMPT)
        self.assertIn("не итоговая цифра", SYSTEM_PROMPT)
        self.assertIn("произведение индикативной ставки и мощности", SYSTEM_PROMPT)
        self.assertIn("подготовит оценку", SYSTEM_PROMPT)
        self.assertIn("несколько тысяч счётчиков", SYSTEM_PROMPT.lower())
        self.assertIn("на балансе", SYSTEM_PROMPT)
        self.assertIn("не утверждай, что продукт подходит", SYSTEM_PROMPT)


class LossSupplementTests(unittest.TestCase):
    def test_general_question_receives_only_missing_limits(self) -> None:
        original = _chunk("20-products/24-losses.md", "Что это", "Платформа ищет вероятные точки.")
        added = commercial_loss_supplements(GENERAL, [original], [INDUSTRY, SALES])

        self.assertEqual([item.headings for item in added], [INDUSTRY.headings, SALES.headings])
        combined = [original, *added]
        self.assertIs(combined[0], original)
        self.assertTrue(_has(combined, "industry"))
        self.assertTrue(_has(combined, "sales"))
        self.assertTrue(_has(combined, "exception"))

    def test_present_limits_are_not_duplicated(self) -> None:
        sources = [
            _chunk("a.md", INDUSTRY.headings, INDUSTRY.text),
            _chunk("b.md", SALES.headings, SALES.text),
        ]
        added = commercial_loss_supplements(GENERAL, sources, [INDUSTRY, SALES])
        self.assertEqual(added, [])

    def test_sales_exception_is_added_when_only_industry_is_present(self) -> None:
        sources = [_chunk("a.md", INDUSTRY.headings, INDUSTRY.text)]
        added = commercial_loss_supplements(
            "Как ваше решение помогает находить хищения электроэнергии?",
            sources,
            [INDUSTRY, SALES],
        )
        self.assertEqual([item.headings for item in added], [SALES.headings])

    def test_other_topics_keep_the_original_context(self) -> None:
        original = [_chunk("faq.md", "Что такое ГТП", "Группа точек поставки.")]
        for question in (
            "Что такое ГТП?",
            "Как работает АСКУЭ?",
            "Расскажите про вашу компанию.",
            "У нас 5 МВт. Можем ли мы стать прямым участником?",
            "Сколько стоит солнечная станция на 15 кВт?",
        ):
            self.assertFalse(is_commercial_loss_question(question))
            self.assertEqual(
                commercial_loss_supplements(question, original, [INDUSTRY, SALES]),
                [],
            )

    def test_meter_count_question_does_not_replace_search_hits(self) -> None:
        original = _chunk("map.md", "Карта продуктов", "Есть продукт поиска потерь.")
        added = commercial_loss_supplements(
            "Подходит ли поиск коммерческих потерь для организации с несколькими тысячами счётчиков?",
            [original],
            [INDUSTRY, SALES],
        )
        self.assertEqual(added[0].document, INDUSTRY.document)
        self.assertNotEqual(added[0].snippet, original.snippet)

    def test_missing_library_fragment_does_not_invent_text(self) -> None:
        added = commercial_loss_supplements(GENERAL, [], [])
        self.assertEqual(added, [])


PRICE_QUESTION = "Посчитайте, сколько стоит солнечная станция 100 кВт при 70 рублях за ватт."
PRICE_ANSWER = (
    "Ориентир «70 рублей за ватт» является индикативной ценой для типовой сетевой станции на кровле. "
    "Итоговая стоимость конкретного объекта зависит от мощности, поэтому она определяется только после обследования. "
    "Для станции мощностью 100 кВт (100 000 Вт) расчёт по этому ориентиру даст сумму около 7 млн рублей. "
    "Однако это не итоговая цифра, а лишь предварительная оценка. "
    "Чтобы получить точную стоимость, специалист проведёт обследование и подготовит оценку. "
    "Вы можете оставить заявку, чтобы начать этот процесс."
)


class PriceTotalGuardTests(unittest.TestCase):
    def test_multiplied_rate_is_removed_and_orientation_stays(self) -> None:
        answer = hold_back_price_total(PRICE_QUESTION, PRICE_ANSWER)

        self.assertIn("70 рублей за ватт", answer)
        self.assertIn("оставить заявку", answer)
        self.assertNotIn("7 млн", answer)
        self.assertNotIn("итоговая стоимость", answer.lower())
        self.assertNotIn("итоговая цифра", answer.lower())
        self.assertNotIn("предварительная оценка", answer.lower())
        self.assertNotIn("точную стоимость", answer.lower())

    def test_short_rate_spelling_is_also_held_back(self) -> None:
        answer = hold_back_price_total(
            "Станция 100 кВт при ориентире 70 руб./Вт.",
            "Получается около 7 млн рублей.",
        )
        self.assertNotIn("7 млн", answer)
        self.assertIn("Денежную сумму", answer)

    def test_clean_price_answer_is_unchanged(self) -> None:
        answer = "Ориентир «70 рублей за ватт» остаётся ориентиром. Специалист подготовит оценку."
        self.assertEqual(hold_back_price_total(PRICE_QUESTION, answer), answer)

    def test_station_dialog_drops_false_precision_and_keeps_orientation(self) -> None:
        question = (
            "Хотим снизить платёж за электроэнергию. Это склад, работает днём. "
            "Кровля большая, смотрим станцию 100 кВт. Сколько она будет стоить?"
        )
        answer = (
            "Ориентир около 70 рублей за ватт остаётся ориентиром. "
            "Точную стоимость для вашего объекта 100 кВт назвать нельзя. "
            "Чтобы получить точную оценку, пришлите счета за электроэнергию за два сопоставимых периода."
        )

        kept = hold_back_price_total(question, answer)

        self.assertIn("70 рублей за ватт", kept)
        self.assertNotIn("точную стоимость", kept.lower())
        self.assertNotIn("точную оценку", kept.lower())
        self.assertNotIn("сопоставим", kept.lower())

    def test_money_wording_drops_false_precision_and_another_stations_total(self) -> None:
        question = "Подскажите, станция примерно на 100 киловатт, кровля плоская. По деньгам на что рассчитывать?"
        answer = (
            "Для станции мощностью 100 кВт можно использовать ориентир около 70 рублей за ватт. "
            "Около 1 млн руб за станцию мощностью 15 кВт. "
            "Итоговая стоимость зависит от обследования. "
            "Точную сумму специалист подготовит после расчёта."
        )

        kept = hold_back_price_total(question, answer)

        self.assertIn("70 рублей за ватт", kept)
        self.assertNotIn("15 кВт", kept)
        self.assertNotIn("1 млн", kept)
        self.assertNotIn("итоговая стоимость", kept.lower())
        self.assertNotIn("точную сумму", kept.lower())

    def test_power_range_without_a_foreign_total_stays(self) -> None:
        question = "Станция на 100 киловатт. По деньгам на что рассчитывать?"
        answer = "Ориентир около 70 рублей за ватт. Типовой диапазон от 15 до 500 кВт."
        self.assertEqual(hold_back_price_total(question, answer), answer)

    def test_fragment_estimate_stays_when_the_rate_is_not_multiplied(self) -> None:
        question = "Сколько стоит солнечная станция на 15 кВт?"
        answer = "Для станции 15 кВт во фрагменте указано около 1 млн руб. Это индикативная цена. Специалист подготовит оценку."
        self.assertEqual(hold_back_price_total(question, answer), answer)

    def test_other_questions_keep_their_wording(self) -> None:
        answer = "АСКУЭ (автоматизированная система коммерческого учёта электроэнергии) собирает показания."
        self.assertEqual(hold_back_price_total("Что такое АСКУЭ?", answer), answer)
        market = "Прямое участие возможно от 20 МВт. Ориентир 1 млн кВт·ч в месяц порогом не является."
        self.assertEqual(
            hold_back_price_total("Хватает ли 5 мегаватт для прямого участия?", market),
            market,
        )
        bills = "Пришлите счета за электроэнергию за два сопоставимых периода и присоединённую мощность."
        self.assertEqual(
            hold_back_price_total("Почему растёт счёт за электроэнергию?", bills),
            bills,
        )
        causes = "\n".join(
            (
                "Счёт растёт по разным причинам:",
                "1. Выросла цена за киловатт-час.",
                "2. Выросло потребление.",
                "3. Сместился профиль нагрузки.",
            )
        )
        self.assertEqual(keep_one_clarifying_item(causes), causes)

    def test_numbered_clarification_keeps_only_the_first_item(self) -> None:
        answer = "\n".join(
            (
                "Объект подходит под солнечную генерацию.",
                "Чтобы подготовить расчёт, уточните, пожалуйста:",
                "1. Регион объекта.",
                "2. Площадь кровли.",
                "3. Присоединённую мощность.",
                "4. Профиль потребления.",
                "Если хотите, оставьте контакты.",
            )
        )

        kept = keep_one_clarifying_item(answer)

        self.assertIn("1. Регион объекта.", kept)
        self.assertNotIn("2. Площадь", kept)
        self.assertNotIn("3. Присоединённую", kept)
        self.assertNotIn("4. Профиль", kept)
        self.assertIn("Если хотите, оставьте контакты.", kept)

    def test_consultant_does_not_return_a_multiplied_total(self) -> None:
        llm = _CaptureLLM(PRICE_ANSWER)
        consultant = Consultant(_settings(), retriever=_LossRetriever(), llm=llm)

        result = consultant.answer(PRICE_QUESTION)

        self.assertEqual(llm.calls, 1)
        self.assertNotIn("7 млн", result.answer)
        self.assertIn("70 рублей за ватт", result.answer)

    def test_consultant_keeps_a_single_clarifying_item(self) -> None:
        llm = _CaptureLLM(
            "Объект подходит.\nУточните, пожалуйста:\n1. Регион объекта.\n2. Площадь кровли.\n3. Присоединённую мощность."
        )
        consultant = Consultant(_settings(), retriever=_LossRetriever(), llm=llm)

        result = consultant.answer("Склад под Москвой, хотим солнечные панели. Имеет смысл смотреть?")

        self.assertEqual(llm.calls, 1)
        self.assertIn("1. Регион объекта.", result.answer)
        self.assertNotIn("2. Площадь кровли.", result.answer)
        self.assertNotIn("3. Присоединённую мощность.", result.answer)


class ConsultantSupplementTests(unittest.TestCase):
    def test_added_limits_follow_the_retrieved_fragments(self) -> None:
        retriever = _LossRetriever()
        llm = _CaptureLLM()
        consultant = Consultant(_settings(), retriever=retriever, llm=llm)

        consultant.answer(GENERAL)

        content = llm.messages[1]["content"]
        self.assertLess(
            content.index("Платформа ищет вероятные точки."),
            content.index("Не подходит промышленным"),
        )
        self.assertIn("Не подходит энергосбытовым", content)
        self.assertIn("сетевые организации на балансе", content)
        self.assertEqual(len(retriever.queries), 1)


def _chunk(document: str, headings: str, snippet: str) -> RetrievedChunk:
    return RetrievedChunk(document=document, snippet=snippet, score=0.5, headings=headings)


def _has(chunks: list[RetrievedChunk], condition: str) -> bool:
    from retrieval import loss_conditions_in

    found: set[str] = set()
    for chunk in chunks:
        found |= loss_conditions_in(f"{chunk.headings}\n{chunk.snippet}")
    return condition in found


class _LossRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        self.queries.append(query)
        return [_chunk("20-products/24-losses.md", "Что это", "Платформа ищет вероятные точки.")]

    def supplement_commercial_losses(
        self,
        query: str,
        sources: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        return commercial_loss_supplements(query, sources, [INDUSTRY, SALES])

    def close(self) -> None:
        return None


class _CaptureLLM:
    def __init__(self, answer: str = "Ответ по фрагментам.") -> None:
        self.messages: list[dict[str, str]] | None = None
        self.answer = answer
        self.calls = 0

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        self.messages = messages
        return self.answer

    def close(self) -> None:
        return None


def _settings():
    from config import AppMode, Settings
    from pathlib import Path

    return Settings(
        mode=AppMode.DEVELOPMENT,
        data_dir=Path("."),
        sqlite_path=Path("energytool.db"),
        llm_base_url="http://llm.example/v1",
        llm_api_key="test-key",
        embedding_base_url="http://embed.example/v1",
        embedder_api_key="embed-key",
        reranker_base_url="",
        reranker_api_key="",
        llm_model="test-model",
        embedding_model="bge-m3",
        reranker_model="",
        temperature=0.0,
        max_tokens=1024,
        max_workers=1,
        top_k=8,
        reranker_top_n=4,
        chunker="common",
        request_timeout_seconds=5.0,
        vector_store="local",
        qdrant_url="",
        qdrant_collection="",
        log_level="WARNING",
        hybrid_search_enabled=False,
    )


if __name__ == "__main__":
    unittest.main()
