"""Пошук за ключовими словами (BM25) — точка порівняння для семантичного.

Той самий набір фрагментів, той самий формат влучень (`Hit`), ті самі
фільтри (спільні функції з `app/index.py`, застосовуються до ранжування).

Рішення:

* **Токенізація** (одна функція для запиту й фрагментів): нижній регістр;
  апострофи (`ʼ ’ ' ` `) видаляються — «звʼязок» і «зв'язок» стають
  одним словом; слово — послідовність літер/цифр. Артикул `OR-X2-BLK`
  лишається цілим токеном *і* розкладається на `or`, `x2`, `blk`: так
  знаходиться і повний артикул, і його частина. Код помилки `E3` — токен
  `e3` без змін.
* **Основа слова.** Для української з відмінюванням потрібне зведення до
  основи. Повноцінний стемер потребує словника (pymorphy3) — зайва
  залежність, тож тут обрізання: слово довше за `KEYWORD_STEM_LEN`
  символів (за замовчуванням 5) обрізається до цієї довжини; токени з
  цифрами, а також короткі слова не змінюються. «повернути» і
  «повернення» → `повер`; «навушники» й «навушнки» (описка) → `навуш`.
  Ціна — хибні збіги на родичах слова («повернути» ≈ «поверхня»). Це
  регульований параметр: `KEYWORD_STEM_LEN=0` вимикає основи.
* **Стоп-слова** — короткий список службових слів: без нього запит «чи
  можна оформити кредит на автомобіль» знаходить «можна» й «на» скрізь.
* **Ранжування** — BM25 (k1=1,5, b=0,75), IDF за формулою Lucene
  `ln(1 + (N − df + 0,5)/(df + 0,5))` — завжди додатний навіть на малій
  колекції (у `rank_bm25` на малих колекціях IDF буває від'ємним). Власна
  реалізація — 30 рядків, залежність від `rank_bm25` не потрібна.
* **Оцінка BM25 — не косинус.** Вона необмежена згори, залежить від
  запиту й колекції; порівнювати її з косинусною схожістю й ставити
  спільний поріг не можна. Щоб злити два списки, беруть позиції (RRF) або
  нормалізують оцінки — див. `app/retrieval.py` у ПР6.
"""

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

from dotenv import load_dotenv

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit, filter_mask

load_dotenv()

STEM_LEN = int(os.getenv("KEYWORD_STEM_LEN", "5"))
K1 = 1.5
B = 0.75

_APOSTROPHES = re.compile("[ʼ’'`‘]")
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)
STOPWORDS = frozenset("""
і й та а але або чи що як це цей ця ці той те то ми ви ти я він вона вони
в у на по з із зі від до за для при про під над без не ні же ж би б
є був була було були буде можна мені мене вас нас їх його її
де коли який яка яке які скільки чому
""".split())


def _stem(token: str, stem_len: int) -> str:
    if stem_len <= 0 or len(token) <= stem_len or any(ch.isdigit() for ch in token):
        return token
    return token[:stem_len]


def tokenize(text: str, stem_len: int | None = None) -> list[str]:
    """Розбити текст на токени для індексування й для запиту."""
    stem_len = STEM_LEN if stem_len is None else stem_len
    text = _APOSTROPHES.sub("", text.casefold())
    tokens: list[str] = []
    for word in _WORD.findall(text):
        parts = [word]
        if "-" in word:
            parts += word.split("-")  # артикул і його складові
        for part in parts:
            if part in STOPWORDS:
                continue
            tokens.append(_stem(part, stem_len))
    return tokens


@dataclass
class KeywordIndex:
    """Обернений індекс: для кожного токена — {номер фрагмента: частота}."""

    chunks: list[Chunk]
    postings: dict[str, dict[int, int]] = field(default_factory=dict)
    lengths: list[int] = field(default_factory=list)
    stem_len: int = STEM_LEN
    extra: dict = field(default_factory=dict)

    @property
    def avg_len(self) -> float:
        return sum(self.lengths) / len(self.lengths) if self.lengths else 0.0

    @property
    def filter_fields(self) -> set[str]:
        return {key for chunk in self.chunks for key in chunk.metadata}


def build(chunks: list[Chunk], stem_len: int | None = None) -> KeywordIndex:
    """Зібрати індекс за словами з тих самих фрагментів, що й векторний."""
    stem_len = STEM_LEN if stem_len is None else stem_len
    postings: dict[str, dict[int, int]] = {}
    lengths = []
    for i, chunk in enumerate(chunks):
        tokens = tokenize(chunk.text, stem_len)
        lengths.append(len(tokens))
        for token, count in Counter(tokens).items():
            postings.setdefault(token, {})[i] = count
    return KeywordIndex(chunks=chunks, postings=postings, lengths=lengths, stem_len=stem_len)


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
) -> list[Hit]:
    """Знайти фрагменти за словами запиту (BM25); фільтри — до ранжування."""
    if top_k < 1:
        raise ValueError("top_k має бути не меншим за 1")
    mask = filter_mask(index.chunks, filters, index.filter_fields)
    n = len(index.chunks)
    avg = index.avg_len or 1.0
    scores: dict[int, float] = {}
    for token in set(tokenize(query, index.stem_len)):
        posting = index.postings.get(token)
        if not posting:
            continue
        df = len(posting)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for i, tf in posting.items():
            if not mask[i]:
                continue
            norm = tf + K1 * (1 - B + B * index.lengths[i] / avg)
            scores[i] = scores.get(i, 0.0) + idf * tf * (K1 + 1) / norm
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [Hit(chunk=index.chunks[i], score=s) for i, s in ranked]
