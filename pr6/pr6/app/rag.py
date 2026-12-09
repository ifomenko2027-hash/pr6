"""Конвеєр відповіді за базою знань: від питання до відповіді з джерелами.

Єдине місце, яке знає всі кроки послідовно: знайти фрагменти
(`retrieval.retrieve`), зібрати контекст (`retrieval.build_context_detailed`),
спитати модель (`llm.ask`), перевірити відповідь і скласти результат для
веб-рівня. Модулі-учасники одне про одного не знають: пошук не знає про
модель, модель — про індекс, веб-рівень — ні про що з цього. Лише тут
зустрічаються вектор запиту (з `embeddings`) і пошук.

Рішення:

* **Порожній відбір → модель не викликається.** Відповідь відома наперед,
  це безкоштовно, швидко й не залежить від настрою моделі. Ми втрачаємо
  питання, де поріг занадто суворий (відмовимо, хоча відповідь була) —
  тому поріг виводиться з даних (ПР5), а в `eval/` рахуються «зайві
  відмови». Виклик моделі «про всяк випадок» коштував би токенів на
  кожне питання поза базою й давав би моделі шанс відповісти «з голови».
* **Моделі не довіряємо.** Після відповіді код перевіряє:
  1. усі номери з `sources` існують серед показаних; неіснуючі
     вилучаються (і з тексту також), факт записується в `warnings`;
  2. `found=true` без жодного дійсного джерела — підозріла відповідь,
     замінюється безпечним текстом, `found=false`;
  3. `found=false` ⇒ джерел немає (навіть якщо модель їх назвала);
  4. числа у відповіді мають зустрічатися в процитованих фрагментах або
     в питанні; ні — відповідь показується, але з попередженням «перевірте
     у джерелі» (`warnings`, `unsupported_numbers`).
* **Що бачить клієнт:** відповідь, позначку «за базою знань / у базі
  немає», *процитовані* джерела й, якщо є, попередження. **Що лишається
  налагодженню:** усі фрагменти, показані моделі (`retrieved`), відкинуті
  бюджетом, відомості про перевірки (`debug`). Сторінка каркаса показує
  `retrieved` у згорнутому блоці — для навчальної роботи це доречно;
  у продакшні його не віддавали б клієнтові.
* Хибне посилання — це помилка *генерації* (фрагмент у контексті був, а
  модель послалася на неіснуючий чи не той), а відсутній у контексті
  факт — помилка *пошуку*; розрізняти їх дозволяє збережений контекст.
"""

import re
import time
from dataclasses import dataclass, field

from . import embeddings, llm, retrieval
from .index import Hit, SearchIndex
from .keyword import KeywordIndex
from .retrieval import Source

NO_INFO_TEXT = (
    "У базі знань немає інформації для відповіді на це питання. "
    "Зверніться, будь ласка, до служби підтримки: пошта й чат на сайті, пн–пт 9:00–18:00."
)
UNVERIFIED_TEXT = (
    "Не вдалося підтвердити відповідь документами бази знань, тому я не наводжу її. "
    "Зверніться, будь ласка, до служби підтримки."
)
MAX_QUESTION_LEN = 1000


class QuestionError(ValueError):
    """Питання не можна обробити (порожнє, задовге)."""


@dataclass
class Answer:
    """Результат конвеєра — те, з чим працює веб-рівень."""

    text: str
    found: bool
    sources: list[Source] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None
    warnings: list[str] = field(default_factory=list)
    debug: dict = field(default_factory=dict)


_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_REF = re.compile(r"\[(\d+)\]")


def _numbers(text: str) -> set[str]:
    """Числа з тексту; «30 000» → «30000»; номери посилань [n] не рахуються."""
    text = _REF.sub(" ", text)
    text = re.sub(r"(?<=\d)[  ](?=\d{3}\b)", "", text)
    return {n.replace(",", ".") for n in _NUMBER.findall(text)}


def _check(data: dict, shown: list[Source], question: str) -> tuple[str, bool, list[Source], list[str], dict]:
    """Перевірити відповідь моделі кодом; повернути (текст, found, джерела,
    попередження, відомості для журналу)."""
    by_ref = {s.ref: s for s in shown}
    claimed = data["sources"]
    valid = [r for r in claimed if r in by_ref]
    invalid = [r for r in claimed if r not in by_ref]
    inline = {int(m) for m in _REF.findall(data["answer"])}
    invalid_inline = sorted(r for r in inline if r not in by_ref)
    info: dict = {"model_found": data["found"], "claimed_sources": claimed,
                  "invalid_refs": sorted(set(invalid) | set(invalid_inline))}
    warnings: list[str] = []
    text = data["answer"]

    if info["invalid_refs"]:
        warnings.append(f"модель послалася на неіснуючі джерела {info['invalid_refs']} — посилання вилучено")
        text = _REF.sub(lambda m: m.group(0) if int(m.group(1)) in by_ref else "", text)
        text = re.sub(r"[ \t]{2,}", " ", text).strip()

    if not data["found"]:
        info["verdict"] = "model_not_found"
        return text, False, [], warnings, info

    if not valid:
        info["verdict"] = "found_without_sources"
        warnings.append("модель заявила «знайдено», але не назвала жодного дійсного джерела")
        return UNVERIFIED_TEXT, False, [], warnings, info

    cited = [by_ref[r] for r in sorted(set(valid))]
    allowed_numbers = _numbers(question)
    for s in cited:
        allowed_numbers |= _numbers(s.chunk.text)
    unsupported = sorted(_numbers(text) - allowed_numbers)
    info["unsupported_numbers"] = unsupported
    if unsupported:
        warnings.append(
            f"у відповіді є числа, яких немає в процитованих джерелах: {', '.join(unsupported)} — перевірте у джерелі"
        )
    info["verdict"] = "ok" if not warnings else "ok_with_warnings"
    return text, True, cited, warnings, info


def answer(
    question: str,
    index: SearchIndex,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None,
    *,
    retrieval_mode: str | None = None,
    threshold: float | None = None,
    order: str | None = None,
) -> Answer:
    """Відповісти на питання за базою знань.

    Необовʼязкові `retrieval_mode`, `threshold`, `order` потрібні лише
    скрипту перевірки (щоб змінювати одну річ за раз), сторінка їх не
    передає. Помилки: `QuestionError`, `index.FilterError`,
    `embeddings.EmbeddingError`, `llm.LLMError`.
    """
    question = (question or "").strip()
    if not question:
        raise QuestionError("питання порожнє — введіть текст")
    if len(question) > MAX_QUESTION_LEN:
        raise QuestionError(f"питання задовге ({len(question)} символів, максимум {MAX_QUESTION_LEN})")

    # --- пошук
    t0 = time.perf_counter()
    mode = retrieval_mode or retrieval.SEARCH_MODE
    vector = embeddings.embed_query(question) if mode in ("semantic", "hybrid") else None
    hits = retrieval.retrieve(question, index, keyword_index, filters,
                              query_vector=vector, mode=mode, threshold=threshold)
    built = retrieval.build_context_detailed(hits, order=order)
    t_retrieval = time.perf_counter() - t0
    shown_hits = [Hit(chunk=s.chunk, score=s.score) for s in built.sources]
    debug = {"mode": mode, "context_tokens_estimate": built.tokens_estimate,
             "truncated": built.truncated,
             "dropped_by_budget": [f"{h.chunk.source} › {h.chunk.metadata.get('heading')}" for h in built.dropped]}

    # --- порожній відбір: модель не потрібна
    if not built.sources:
        debug["verdict"] = "no_retrieval"
        return Answer(text=NO_INFO_TEXT, found=False, retrieved=[], model=None,
                      elapsed={"retrieval": t_retrieval, "generation": 0.0},
                      usage=None, debug=debug)

    # --- модель
    result = llm.ask(question, built.text)
    data = result["data"]
    text, found, cited, warnings, info = _check(data, built.sources, question)
    debug.update(info)
    debug["attempts"] = result["attempts"]
    debug["context"] = built.text
    return Answer(
        text=text, found=found, sources=cited, retrieved=shown_hits,
        model=result["model"],
        elapsed={"retrieval": t_retrieval, "generation": result["elapsed"]},
        usage=result["usage"], warnings=warnings, debug=debug,
    )
