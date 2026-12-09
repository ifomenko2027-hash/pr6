"""Модуль ембедінгів: єдине місце застосунку, яке знає, яка модель
перетворює текст на вектор і як її викликати.

Індекс (`app/index.py`) і веб-рівень (`app/main.py`) отримують звідси
готові вектори й не знають, локальна це модель чи API. Замінивши модель
тут, ви не змінюєте решту коду — але маєте перебудувати індекс: вектори
різних моделей непорівнянні.

Рішення:

* **Модель** — `intfloat/multilingual-e5-small`: 384 виміри, ~118 млн
  параметрів, багатомовна (українська, англійська в одному просторі),
  вистачає CPU, вхід до 512 токенів.
* **Префікси.** За карткою моделі e5 тренували з `query: ` для запиту й
  `passage: ` для тексту; без них видача гіршає без жодної помилки. Для
  інших моделей (наприклад, paraphrase-multilingual-MiniLM) префікси не
  потрібні. Тому вони визначаються за назвою моделі й перевизначаються
  в `.env` (`EMBEDDING_QUERY_PREFIX`, `EMBEDDING_PASSAGE_PREFIX`) — це
  дозволяє перевірити «що дають префікси» одним рядком у `.env`.
* **Нормалізація** — тут, при кодуванні: вектори одиничної довжини, тож
  косинус у індексі — звичайний скалярний добуток. Індекс усе одно
  нормалізує сам (див. `index.build`) — не покладається на цей модуль.
* **Пакети** — `batch_size=32`: для сотень фрагментів це секунди на CPU.
* **Обрізання входу.** Модель мовчки відкидає все після `max_seq_length`
  токенів. `embed_passages` рахує, скільки фрагментів не вмістилося, і
  попереджає про це.
"""

import os
import sys
from functools import lru_cache

import numpy as np
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")


def _prefixes() -> tuple[str, str]:
    """Префікси для запиту й тексту: з `.env` або за назвою моделі."""
    is_e5 = "e5" in MODEL_NAME.lower()
    query = os.getenv("EMBEDDING_QUERY_PREFIX")
    passage = os.getenv("EMBEDDING_PASSAGE_PREFIX")
    return (
        query if query is not None else ("query: " if is_e5 else ""),
        passage if passage is not None else ("passage: " if is_e5 else ""),
    )


class EmbeddingError(RuntimeError):
    """Модель ембедінгів недоступна або не змогла закодувати текст."""


@lru_cache(maxsize=1)
def get_model():
    """Повернути готову до роботи модель (створюється один раз).

    Перший виклик завантажує модель із диска (або з Hugging Face Hub, якщо
    вона ще не скачана) — секунди й сотні МБ памʼяті; наступні повертають
    ту саму.
    """
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(MODEL_NAME)
    except Exception as exc:  # noqa: BLE001
        raise EmbeddingError(
            f"не вдалося завантажити модель ембедінгів {MODEL_NAME!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def embed_passages(texts: list[str]) -> np.ndarray:
    """Перетворити тексти фрагментів на вектори (кількість × розмірність)."""
    if not texts:
        raise EmbeddingError("немає текстів для кодування")
    model = get_model()
    _, passage_prefix = _prefixes()
    prefixed = [passage_prefix + t for t in texts]

    try:  # діагностика не має ламати індексування
        limit = getattr(model, "max_seq_length", None)
        if limit:
            lengths = [len(ids) for ids in model.tokenizer(prefixed, add_special_tokens=True)["input_ids"]]
            too_long = [n for n in lengths if n > limit]
            if too_long:
                print(
                    f"УВАГА: {len(too_long)} фрагментів довші за {limit} токенів "
                    f"(макс. {max(too_long)}) — кінець буде обрізано моделлю. "
                    "Зменште CHUNK_SIZE.",
                    file=sys.stderr,
                )
            print(f"  токенів на фрагмент: середнє {sum(lengths) // len(lengths)}, "
                  f"макс {max(lengths)} (ліміт моделі {limit})")
    except Exception as exc:  # noqa: BLE001
        print(f"  (не вдалося порахувати токени: {type(exc).__name__})", file=sys.stderr)

    vectors = model.encode(
        prefixed, batch_size=32, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    """Перетворити запит на вектор тієї самої розмірності (один вимір)."""
    model = get_model()
    query_prefix, _ = _prefixes()
    vector = model.encode(
        [query_prefix + text], normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )[0]
    return np.asarray(vector, dtype=np.float32)
