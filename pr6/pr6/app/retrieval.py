"""Відбір фрагментів для моделі та збирання контексту.

Між пошуком із ПР5 і мовною моделлю стоїть шар, який вирішує, *що саме*
модель побачить. Пошук (`index.search`, `keyword.search`) сюди
імпортується з ПР5 без змін; веб-рівень сюди не звертається.

Рішення:

* **Запобіжники — константи в коді** (`FORCED_FILTERS`), а не параметри
  запиту. Сторінка й API передають лише користувацькі фільтри (товар,
  категорія); поля `audience` і `status` у них *перезаписуються* силою:
  `{"audience": "персонал"}` з API дає ті самі клієнтські результати.
  Фільтр за неіснуючим полем — як і в ПР5, помилка `FilterError`, а не
  обхід. Додатково — друга лінія: після пошуку кожне влучення
  перевіряється ще раз (`_allowed`), на випадок помилки у фільтрі індексу.
* **Архівні редакції моделі не показуються** (`status=чинний`). Якщо
  дати моделі обидві редакції доставки, відповідь про «безкоштовну
  доставку» може змішати 1500 і 2000 грн; пояснювати модель, яка з двох
  чинна, — перекладати на неї те, що вирішується фільтром. Ціна: питання
  про замовлення, оформлене до 1.08.2026, отримає відповідь за
  чинними правилами. Інструкція (`llm.py`) каже моделі прямо
  зазначати, що йдеться про чинні правила, а такі випадки варто передавати
  оператору.
* **Режим пошуку** `RAG_SEARCH_MODE`: `hybrid` (за замовчуванням),
  `semantic`, `keyword`. У `hybrid` кандидатів добирає семантичний пошук
  (він же дає поріг), а злиття з BM25 — за позиціями (RRF), бо оцінки
  косинуса й BM25 в різних одиницях і їх не можна додавати чи порівнювати.
  BM25 піднімає фрагменти з точним збігом слів (коди, артикули), але
  *не додає* кандидатів, які не пройшли семантичний поріг: поріг —
  єдиний детермінований сигнал «в базі про це немає».
* **Широко шукаємо, вузько віддаємо**: `SEARCH_TOP_K` (8) → не більше
  `RAG_MAX_PER_DOC` (2) фрагментів з одного документа → `RAG_CONTEXT_CHUNKS`
  (4). Два фрагменти з одного документа лишаємо навмисно: сусідні
  розділи інструкції часто потрібні разом; три — вже витіснять другий
  документ у питаннях «з двох документів» (повернення + бонуси).
* **Порядок у контексті**: `RAG_ORDER=best_first` (найкращий першим) або
  `edges` (найкращий першим, другий — останнім: моделі краще
  використовують початок і кінець контексту). Що краще — показує
  перевірка в `eval/`, а не віра.
* **Бюджет**: токени оцінюються за довжиною (`RAG_CHARS_PER_TOKEN` символів
  на токен, 3 для кирилиці — з запасом). Те, що не вмістилося,
  відкидається цілим фрагментом і фіксується в `dropped`. Єдиний
  виняток — найкращий фрагмент: якщо він сам більший за бюджет, його
  обрізають (дослівний початок), бо без нього контекст безглуздий.
"""

import os
import re
from dataclasses import dataclass, field

from dotenv import load_dotenv

from . import index as index_mod
from . import keyword as keyword_mod
from .documents import Chunk
from .index import Hit, SearchIndex
from .keyword import KeywordIndex

load_dotenv()

CONTEXT_CHUNKS = int(os.getenv("RAG_CONTEXT_CHUNKS", "4"))
CONTEXT_BUDGET = int(os.getenv("RAG_CONTEXT_BUDGET", "1500"))
MAX_PER_DOC = int(os.getenv("RAG_MAX_PER_DOC", "2"))
SEARCH_MODE = os.getenv("RAG_SEARCH_MODE", "hybrid")
ORDER = os.getenv("RAG_ORDER", "best_first")
CHARS_PER_TOKEN = float(os.getenv("RAG_CHARS_PER_TOKEN", "3"))
RRF_K = 60

# Запобіжники. Не приймаються зі сторінки й не зʼявляються в `AskRequest`.
FORCED_FILTERS = {"audience": "клієнти", "status": "чинний"}


@dataclass
class Source:
    """Джерело, показане моделі й користувачеві.

    `ref` — номер у контексті, на який модель посилається у відповіді.
    """

    ref: int
    chunk: Chunk
    score: float


@dataclass
class ContextBuild:
    """Результат збирання контексту з відомостями для налагодження."""

    text: str
    sources: list[Source]
    dropped: list[Hit] = field(default_factory=list)
    truncated: bool = False
    tokens_estimate: int = 0


def estimate_tokens(text: str) -> int:
    """Груба оцінка токенів: довжина / символів-на-токен (з запасом)."""
    return int(len(text) / CHARS_PER_TOKEN) + 1


def _allowed(chunk: Chunk) -> bool:
    return all(
        str(chunk.metadata.get(k, "")).strip().casefold() == v.casefold()
        for k, v in FORCED_FILTERS.items()
    )


def effective_filters(user_filters: dict | None, allowed_fields: set[str]) -> dict:
    """Користувацькі фільтри + примусові. Примусові перезаписують однойменні."""
    validated = index_mod.validate_filters(user_filters, allowed_fields)  # кине FilterError
    merged = {k: sorted(v) for k, v in validated.items() if k not in FORCED_FILTERS}
    merged.update(FORCED_FILTERS)
    return merged


def _rrf(rankings: list[list[int]]) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for pos, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + pos)
    return fused


def retrieve(
    query: str,
    index: SearchIndex,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None,
    *,
    query_vector=None,
    mode: str | None = None,
    threshold: float | None = None,
) -> list[Hit]:
    """Знайти фрагменти, які варто показати моделі.

    Повертає влучення для контексту (до `RAG_CONTEXT_CHUNKS`); порожній
    список означає «у базі знань про це немає» — модель не викликається.
    `query_vector` передає `rag.py`, щоб цей модуль не знав про модель
    ембедінгів; `mode` і `threshold` — для перевірки в `eval/`.
    """
    mode = mode or SEARCH_MODE
    threshold = index_mod.SIMILARITY_THRESHOLD if threshold is None else threshold
    safe = effective_filters(filters, index.filter_fields)
    width = max(index_mod.DEFAULT_TOP_K, CONTEXT_CHUNKS)

    sem_hits: list[Hit] = []
    kw_hits: list[Hit] = []
    if mode in ("semantic", "hybrid"):
        if query_vector is None:
            raise ValueError("для семантичного пошуку потрібен вектор запиту")
        sem_hits = index_mod.search(index, query_vector, top_k=width, filters=safe, threshold=threshold)
        sem_hits = [h for h in sem_hits if _allowed(h.chunk)]
    if mode in ("keyword", "hybrid"):
        if keyword_index is None:
            raise ValueError("індекс за словами не збудовано")
        kw_hits = keyword_mod.search(keyword_index, query, top_k=width, filters=safe)
        kw_hits = [h for h in kw_hits if _allowed(h.chunk)]

    if mode == "semantic":
        hits = sem_hits
    elif mode == "keyword":
        hits = kw_hits
    else:
        # Кандидати — лише ті, що пройшли семантичний поріг; BM25 міняє порядок.
        key = lambda h: (h.chunk.source, h.chunk.metadata.get("heading"), h.chunk.metadata.get("part"))  # noqa: E731
        sem_rank = [key(h) for h in sem_hits]
        kw_rank = [key(h) for h in kw_hits]
        fused = _rrf([sem_rank, kw_rank])
        hits = sorted(sem_hits, key=lambda h: -fused[key(h)])

    # Згортання: не більше MAX_PER_DOC фрагментів з одного документа.
    per_doc: dict[str, int] = {}
    selected: list[Hit] = []
    for hit in hits:
        if per_doc.get(hit.chunk.source, 0) >= MAX_PER_DOC:
            continue
        per_doc[hit.chunk.source] = per_doc.get(hit.chunk.source, 0) + 1
        selected.append(hit)
        if len(selected) == CONTEXT_CHUNKS:
            break
    return selected


_TAG = re.compile(r"</?\s*(context|question|fragment)\b[^>]*>", re.IGNORECASE)


def neutralize(text: str) -> str:
    """Прибрати з недовіреного тексту наші роздільники, щоб фрагмент чи
    питання не могли «закрити» свою ділянку запиту й дописати вказівку."""
    return _TAG.sub("", text)


def label(chunk: Chunk, ref: int) -> str:
    """Позначка фрагмента: номер, назва документа, розділ, дата редакції."""
    m = chunk.metadata
    heading = f" › {m['heading']}" if m.get("heading") and m["heading"] != "Вступ" else ""
    date = f" (редакція {m['updated']})" if m.get("updated") else ""
    return f"[{ref}] {m.get('title', chunk.source)}{heading}{date}"


def _order(hits: list[Hit], order: str) -> list[Hit]:
    if order == "edges" and len(hits) > 2:
        return [hits[0], *hits[2:], hits[1]]
    return list(hits)


def build_context_detailed(
    hits: list[Hit], budget: int = CONTEXT_BUDGET, order: str | None = None
) -> ContextBuild:
    """Зібрати контекст: пронумеровані фрагменти дослівно, у межах бюджету."""
    ordered = _order(hits, order or ORDER)
    parts: list[str] = []
    sources: list[Source] = []
    dropped: list[Hit] = []
    used = 0
    truncated = False
    best = hits[0] if hits else None
    for hit in ordered:
        ref = len(sources) + 1
        header = label(hit.chunk, ref)
        body = neutralize(hit.chunk.text)
        cost = estimate_tokens(header + "\n" + body)
        if used + cost > budget:
            if hit is best and not sources:
                room = max(int((budget - estimate_tokens(header)) * CHARS_PER_TOKEN), 100)
                body = body[:room].rstrip() + " …"
                cost = estimate_tokens(header + "\n" + body)
                truncated = True
            else:
                dropped.append(hit)
                continue
        parts.append(f"{header}\n{body}")
        sources.append(Source(ref=ref, chunk=hit.chunk, score=hit.score))
        used += cost
    return ContextBuild("\n\n".join(parts), sources, dropped, truncated, used)


def build_context(hits: list[Hit], budget: int = CONTEXT_BUDGET) -> tuple[str, list[Source]]:
    """Те саме, що `build_context_detailed`, у вигляді пари (текст, джерела)."""
    built = build_context_detailed(hits, budget)
    return built.text, built.sources
