"""Векторний індекс: зберігання векторів фрагментів і пошук найближчих.

Індекс — це вектори всіх фрагментів, самі фрагменти з метаданими й назва
моделі, якою вектори отримано. Він будується окремою командою
(`ingest.py`) і зберігається на диску, а застосунок при старті лише
читає його.

Рішення:

* **Міра** — косинусна схожість. Вектори нормалізуються в `build`, тож
  схожість запиту з усіма фрагментами — один добуток матриці на вектор.
* **Пошук** — повний перебір (numpy): для сотень і тисяч фрагментів це
  мілісекунди й нуль втрат точності. Бібліотека наближеного пошуку (HNSW,
  IVF) додала б швидкість на мільйонах векторів, але забрала б точність
  (може пропустити справжнього сусіда), простоту й можливість легко
  фільтрувати за метаданими.
* **Формат** — `vectors.npy` (float32), `chunks.json` (фрагменти з
  метаданими), `meta.json` (назва моделі, розмірність, кількість, дата,
  параметри поділу). Назва моделі й розмірність перевіряються при
  читанні й при пошуку: вектор іншої моделі не вдасть, що все гаразд.
* **Фільтри — до ранжування.** Спочатку відбираються дозволені
  фрагменти, потім серед них береться top-k. Якби навпаки (взяти top-k,
  потім відфільтрувати), після фільтра могло б лишитися 0–1 із 5 — навіть
  якщо дозволених і релевантних фрагментів у колекції вистачає. Для
  фільтра за аудиторією це ще й межа безпеки: недозволений фрагмент
  не бере участі в ранжуванні взагалі.
* **Невідоме поле фільтра** — помилка (`FilterError`), а не мовчазне
  «нічого не знайдено»: `{"produkt": "..."}` з опискою інакше виглядав би
  як порожня видача.
* **Поріг** — `SIMILARITY_THRESHOLD` із `.env`; значення виводиться з
  власних запитів скриптом `compare/run_compare.py` (див. висновки).
"""

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .documents import CHUNK_OVERLAP, CHUNK_SIZE, Chunk

load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"

DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
SIMILARITY_THRESHOLD: float | None = float(_threshold) if _threshold else None


class IndexProblem(Exception):
    """Базова помилка індексу."""


class IndexNotBuilt(IndexProblem):
    """Індексу немає або він пошкоджений — треба виконати `python ingest.py`."""


class IndexMismatch(IndexProblem):
    """Індекс збудовано іншою моделлю, ніж та, що кодує запити."""


class FilterError(ValueError):
    """Фільтр за неіснуючим полем або з неприпустимим значенням."""


@dataclass
class Hit:
    """Одне влучення пошуку: фрагмент і оцінка його схожості із запитом."""

    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    """Індекс у памʼяті.

    `vectors` — масив (кількість фрагментів × розмірність); рядок i
    відповідає `chunks[i]`. `model_name` — модель, якою отримано вектори.
    """

    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def filter_fields(self) -> set[str]:
        """Поля метаданих, за якими можна фільтрувати."""
        return {key for chunk in self.chunks for key in chunk.metadata}


# ---------------------------------------------------------------- фільтри

def _norm(value) -> str:
    return str(value).strip().casefold()


def validate_filters(filters: dict | None, allowed: set[str]) -> dict:
    """Перевірити фільтри; повернути нормалізований словник {поле: набір значень}."""
    if not filters:
        return {}
    if not isinstance(filters, dict):
        raise FilterError("фільтри мають бути обʼєктом {поле: значення}")
    result = {}
    for key, value in filters.items():
        if key not in allowed:
            raise FilterError(
                f"невідоме поле фільтра {key!r}; доступні: {', '.join(sorted(allowed))}"
            )
        values = value if isinstance(value, (list, tuple, set)) else [value]
        result[key] = {_norm(v) for v in values}
    return result


def matches(metadata: dict, normalized_filters: dict) -> bool:
    """Чи відповідає фрагмент усім фільтрам (І між полями, АБО між значеннями)."""
    return all(_norm(metadata.get(key, "")) in values for key, values in normalized_filters.items())


def filter_mask(chunks: list[Chunk], filters: dict | None, allowed: set[str]) -> np.ndarray:
    """Булева маска дозволених фрагментів. Спільна для обох способів пошуку."""
    normalized = validate_filters(filters, allowed)
    return np.array([matches(c.metadata, normalized) for c in chunks], dtype=bool)


# ------------------------------------------------------------- збирання

def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str) -> SearchIndex:
    """Зібрати індекс: перевірити розміри й нормалізувати вектори."""
    if not chunks:
        raise ValueError("немає фрагментів для індексу")
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError(
            f"векторів {vectors.shape[0] if vectors.ndim == 2 else '?'}, "
            f"фрагментів {len(chunks)} — кількості мають збігатися"
        )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return SearchIndex(
        chunks=chunks,
        vectors=vectors / norms,
        model_name=model_name,
        extra={"chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP},
    )


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    """Зберегти індекс на диск (vectors.npy, chunks.json, meta.json)."""
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "vectors.npy", index.vectors)
    (path / "chunks.json").write_text(
        json.dumps(
            [{"text": c.text, "source": c.source, "metadata": c.metadata} for c in index.chunks],
            ensure_ascii=False, indent=1,
        ),
        encoding="utf-8",
    )
    (path / "meta.json").write_text(
        json.dumps(
            {
                "model_name": index.model_name,
                "dim": int(index.vectors.shape[1]),
                "count": len(index.chunks),
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **index.extra,
            },
            ensure_ascii=False, indent=1,
        ),
        encoding="utf-8",
    )


def load(path: Path = INDEX_DIR) -> SearchIndex:
    """Прочитати індекс із диска; якщо його немає чи він зіпсований —
    `IndexNotBuilt` із поясненням, що робити."""
    hint = "виконайте `python ingest.py` з папки проєкту"
    files = [path / "vectors.npy", path / "chunks.json", path / "meta.json"]
    if not all(f.exists() for f in files):
        raise IndexNotBuilt(f"індекс не збудовано ({path}) — {hint}")
    try:
        meta = json.loads(files[2].read_text(encoding="utf-8"))
        raw = json.loads(files[1].read_text(encoding="utf-8"))
        vectors = np.load(files[0])
        chunks = [Chunk(text=c["text"], source=c["source"], metadata=c["metadata"]) for c in raw]
    except Exception as exc:  # noqa: BLE001
        raise IndexNotBuilt(f"індекс пошкоджено ({type(exc).__name__}: {exc}) — {hint}") from exc
    if vectors.shape[0] != len(chunks) or vectors.shape[0] != meta.get("count"):
        raise IndexNotBuilt(f"індекс неузгоджений: файли від різних збірок — {hint}")
    extra = {k: v for k, v in meta.items() if k not in ("model_name",)}
    return SearchIndex(chunks=chunks, vectors=vectors, model_name=meta["model_name"], extra=extra)


def check_compatible(index: SearchIndex, model_name: str) -> None:
    """Підняти `IndexMismatch`, якщо індекс збудовано іншою моделлю."""
    if index.model_name != model_name:
        raise IndexMismatch(
            f"індекс збудовано моделлю {index.model_name!r}, а запити кодує "
            f"{model_name!r} — вектори непорівнянні; перебудуйте індекс "
            "(`python ingest.py`) або поверніть EMBEDDING_MODEL у .env"
        )


# ----------------------------------------------------------------- пошук

def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    threshold: float | None = SIMILARITY_THRESHOLD,
) -> list[Hit]:
    """Знайти top-k фрагментів, найближчих до вектора запиту.

    Фільтри застосовуються до ранжування; поле `updated` порівнюється як
    точний рядок (`2026-08-01`). Повертає до `top_k` влучень за спаданням
    косинусної схожості; ті, що нижче `threshold`, відкидаються.
    """
    if top_k < 1:
        raise ValueError("top_k має бути не меншим за 1")
    query_vector = np.asarray(query_vector, dtype=np.float32).ravel()
    if query_vector.shape[0] != index.vectors.shape[1]:
        raise IndexMismatch(
            f"розмірність запиту {query_vector.shape[0]} ≠ розмірності індексу "
            f"{index.vectors.shape[1]}: запит і індекс — з різних моделей"
        )
    norm = np.linalg.norm(query_vector)
    if norm == 0:
        return []
    query_vector = query_vector / norm

    mask = filter_mask(index.chunks, filters, index.filter_fields)
    candidates = np.flatnonzero(mask)
    if candidates.size == 0:
        return []
    scores = index.vectors[candidates] @ query_vector
    order = np.argsort(-scores, kind="stable")
    hits = []
    for pos in order:
        score = float(scores[pos])
        if threshold is not None and score < threshold:
            break  # далі оцінки лише менші
        hits.append(Hit(chunk=index.chunks[candidates[pos]], score=score))
        if len(hits) == top_k:
            break
    return hits
