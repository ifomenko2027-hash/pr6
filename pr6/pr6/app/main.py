"""Веб-рівень застосунку: сторінка помічника і JSON-ендпоінти.

Цей файл не знає ані як шукаються фрагменти, ані як збирається контекст,
ані якою моделлю й за якою інструкцією отримано відповідь — усе це
лишається в `app/retrieval.py`, `app/llm.py`, `app/schema.py` і
поєднується в `app/rag.py`. Тут вирішується інше: що застосунок приймає
від сторінки, що віддає їй і з яким HTTP-статусом.

Індекс будується заздалегідь командою `python ingest.py` (з папки pr6),
а тут лише читається при старті — як у ПР5.

Запуск із папки pr6:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import embeddings, index, keyword, llm, rag

app = FastAPI(title="Помічник за базою знань — ПР6")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"

# `audience` і `status` — рішення коду (див. `retrieval.FORCED_FILTERS`).
# Якщо вони прийдуть в API, тут їх відкидають із повідомленням, а в
# `retrieval` вони ще й перезаписуються — друга лінія оборони.

LLM_STATUS = {
    "config": 503, "auth": 502, "rate_limit": 429, "timeout": 504,
    "unavailable": 503, "bad_request": 502, "invalid_response": 502,
}


class AskRequest(BaseModel):
    """Те, що надсилає сторінка: питання й користувацькі фільтри."""

    question: str
    filters: dict = {}


def hit_to_dict(hit: index.Hit) -> dict:
    return {
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


def answer_to_dict(result: rag.Answer) -> dict:
    """Перетворити результат конвеєра на те, що піде на сторінку."""
    debug = {k: v for k, v in result.debug.items() if k != "context"}
    return {
        "answer": result.text,
        "found": result.found,
        "sources": [
            {"ref": s.ref, "score": s.score, "source": s.chunk.source,
             "metadata": s.chunk.metadata, "text": s.chunk.text}
            for s in result.sources
        ],
        "retrieved": [hit_to_dict(h) for h in result.retrieved],
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
        "warnings": result.warnings,
        "debug": debug,
    }


@app.on_event("startup")
def load_indexes() -> None:
    """Прочитати індекс і зібрати індекс за словами. Без індексу (або з
    індексом іншої моделі) застосунок стартує й пояснює, що робити."""
    app.state.index = None
    app.state.keyword_index = None
    app.state.problem = None
    try:
        idx = index.load()
        index.check_compatible(idx, embeddings.MODEL_NAME)
    except Exception as exc:  # noqa: BLE001 — старт не має падати
        app.state.problem = str(exc) if isinstance(exc, index.IndexProblem) else f"{type(exc).__name__}: {exc}"
        print(f"Індекс не завантажено: {app.state.problem}")
        return
    app.state.index = idx
    app.state.keyword_index = keyword.build(idx.chunks)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку помічника."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    """Стан індексу й налаштувань моделі (без секретів)."""
    idx = app.state.index
    if idx is None:
        return {"ready": False,
                "hint": app.state.problem or "індекс не збудовано — виконайте python ingest.py"}
    sources = {chunk.source for chunk in idx.chunks}
    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len(sources),
        "model": idx.model_name,
        "llm_configured": llm.is_configured(),
        "threshold": index.SIMILARITY_THRESHOLD,
    }


def _error(status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


@app.post("/api/ask")
def api_ask(payload: AskRequest) -> dict:
    """Відповісти на питання й повернути відповідь із джерелами.

    Статуси: 400 — порожнє чи задовге питання, невідомий або заборонений
    фільтр; 503 — індексу немає, модель не налаштована чи недоступна;
    429 — ліміт моделі; 504 — таймаут; 502 — модель відхилила ключ чи
    повернула невалідну відповідь. 500 лише для непередбаченого, теж
    із поясненням.
    """
    filters = payload.filters or {}
    if not isinstance(filters, dict):
        raise _error(400, "фільтри мають бути обʼєктом {поле: значення}")
    forbidden = [k for k in filters if k in ("audience", "status")]
    if forbidden:
        raise _error(400, f"фільтр {', '.join(forbidden)} задає код, а не користувач")
    idx = app.state.index
    if idx is None:
        raise _error(503, app.state.problem or "індекс не збудовано — виконайте python ingest.py")
    try:
        result = rag.answer(payload.question, idx, app.state.keyword_index, filters=filters or None)
    except rag.QuestionError as exc:
        raise _error(400, str(exc)) from exc
    except index.FilterError as exc:
        raise _error(400, str(exc)) from exc
    except index.IndexProblem as exc:
        raise _error(503, str(exc)) from exc
    except embeddings.EmbeddingError as exc:
        raise _error(503, f"модель ембедінгів недоступна: {exc}") from exc
    except llm.LLMError as exc:
        raise _error(LLM_STATUS.get(exc.kind, 502), str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise _error(500, f"внутрішня помилка: {type(exc).__name__}: {exc}") from exc
    return answer_to_dict(result)
