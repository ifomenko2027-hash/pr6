"""Колекція документів: читання, метадані, поділ на фрагменти.

Це єдине місце, яке знає, як влаштовані файли в `docs/`: де в них
метадані, як розмічено текст, за якими межами його ділити. Решта
застосунку працює з готовими фрагментами (`Chunk`) і не читає файлів.

Розбір блоку метаданих реалізовано: це формат файлів, а не предмет
роботи. Поділ на фрагменти — заготовка: розмір, межі, перекриття і те,
що саме потрапляє в кожен фрагмент, — рішення з розділу 2 практичної
роботи.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = Path(__file__).parent.parent / "docs"

# Параметри поділу — відправна точка, а не рекомендація. У чому їх
# рахувати (символи, слова, токени моделі) і як застосовувати, коли
# ділите за заголовками, — ваше рішення.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


@dataclass
class Chunk:
    """Фрагмент документа — одиниця індексування й пошуку.

    `text` — те, що перетворюється на вектор і показується в результатах.
    `source` — імʼя файлу, з якого взято фрагмент.
    `metadata` — поля з блоку метаданих файлу (title, category, product,
    audience, updated, status) плюс те, що ви вирішите додати самі:
    заголовок розділу, порядковий номер фрагмента, позицію в документі.
    Фільтри пошуку працюють саме з цим словником.
    """

    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Відокремити блок метаданих від тексту документа.

    Блок — рядки `ключ: значення` між двома рядками `---` на початку
    файлу. Повертає словник метаданих і решту тексту. Порожні значення
    (`product:` без нічого) стають порожнім рядком. Якщо блоку немає —
    порожній словник і текст як є.
    """
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    metadata: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1:]).lstrip("\n")
            return metadata, body
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[str, dict, str]]:
    """Прочитати всі документи колекції.

    Повертає список трійок (імʼя файлу, метадані, текст) для кожного
    `*.md` у папці, крім `README.md` — він описує колекцію, а не є її
    частиною. Порядок — за іменем файлу, щоб індекс будувався однаково
    від запуску до запуску.
    """
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        documents.append((path.name, metadata, body))
    return documents


def _sections(body: str) -> list[tuple[str, str]]:
    """Розрізати документ за заголовками другого рівня.

    Повертає пари (заголовок розділу, текст розділу). Заголовок першого
    рівня (`# Назва`) — це назва документа, вона вже є в метаданих, тож
    у текст не береться. Усе, що стоїть між нею й першим `##`, — вступ:
    у ньому, наприклад, застереження архівної редакції, і втрачати його
    не можна.
    """
    sections: list[tuple[str, list[str]]] = [("Вступ", [])]
    in_code = False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif not in_code and line.startswith("# "):
            continue
        else:
            sections[-1][1].append(line)
    result = []
    for heading, lines in sections:
        text = "\n".join(lines).strip()
        if text:
            result.append((heading, text))
    return result


_LIST_ITEM = re.compile(r"\s*([-*]|\d+\.)\s")
_ROW = "\x00"  # позначка рядка таблиці в списку одиниць


def _units(text: str) -> list[str]:
    """Розбити розділ на неподільні одиниці: абзаци, пункти списків,
    рядки таблиці.

    Пункт списку з продовженням на наступному рядку (відступ) лишається
    одним цілим: умову не можна відрізати від числа. Рядки таблиці
    позначаються `_ROW`, щоб `_pack` міг повторити шапку таблиці в кожній
    порції.
    """
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip("\n")
        if not block.strip():
            continue
        lines = block.splitlines()
        if lines[0].lstrip().startswith("|"):
            units.extend(_ROW + line for line in lines)
        elif _LIST_ITEM.match(lines[0]):
            current: list[str] = []
            for line in lines:
                if _LIST_ITEM.match(line) and current:
                    units.append("\n".join(current))
                    current = []
                current.append(line)
            units.append("\n".join(current))
        else:
            units.append(block)
    return units


def _pack(units: list[str], size: int, overlap: int) -> list[str]:
    """Зібрати одиниці в порції не більші за `size` символів.

    Одиниця не розрізається, тож єдина одиниця, довша за `size`, стає
    окремою порцією. Перекриття — кінцеві одиниці попередньої порції
    сумарною довжиною до `overlap` символів: умова, що стоїть на межі,
    вціліє принаймні в одному з фрагментів. Шапка таблиці (перші два
    рядки: назви колонок і роздільник) повторюється в кожній порції, де
    є рядки таблиці, — без неї «Львів | вул. Городоцька, 120 | усі
    товари» не каже, що означає кожна колонка.
    """
    table_head: list[str] = []
    body: list[str] = []
    for u in units:
        if u.startswith(_ROW) and len(table_head) < 2 and not body:
            table_head.append(u[len(_ROW):])
        else:
            body.append(u)

    def plain(u: str) -> str:
        return u[len(_ROW):] if u.startswith(_ROW) else u

    portions: list[list[str]] = []
    current: list[str] = []
    length = 0
    for u in body:
        if current and length + len(plain(u)) + 1 > size:
            portions.append(current)
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(plain(prev)) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(plain(prev)) + 1
            current, length = tail, tail_len
        current.append(u)
        length += len(plain(u)) + 1
    if current:
        portions.append(current)

    texts = []
    for portion in portions:
        lines = [plain(u) for u in portion]
        if table_head and any(u.startswith(_ROW) for u in portion):
            lines = table_head + lines
        texts.append("\n".join(lines))
    return texts


def split(text: str, source: str, metadata: dict) -> list[Chunk]:
    """Поділити текст документа на фрагменти.

    Рішення:

    * **межі — розділи (`##`)**, а всередині завеликого розділу — абзаци,
      пункти списків і рядки таблиць. Розділ у цій колекції — одна тема
      («Заряджання», «Коди помилок»), тож вектор фрагмента не є «середнім»
      між темами. Вікно фіксованої довжини розрізало б розділ там, де
      випадне: посеред пункту або між кодом помилки та його поясненням.
    * **розмір** — `CHUNK_SIZE` символів (за замовчуванням 600) для
      розділу, що не вміщується; це з запасом нижче за 512 токенів входу
      e5-small навіть для української (≈2–3 символи на токен) із
      заголовком і префіксом. Менші розділи лишаються цілими: склеювати
      різні розділи сенсу немає.
    * **перекриття** — `CHUNK_OVERLAP` символів, лише між порціями одного
      розділу й лише цілими одиницями (пунктами, абзацами).
    * **текст фрагмента** починається з рядка «Назва документа — Розділ»:
      інакше «Утримуйте кнопку 10 секунд» не каже, про який пристрій
      ідеться, а чотири інструкції з однаковими розділами нічим не
      відрізнялися б у векторі. Ціна — заголовок бачить і користувач; це
      прийнятно: він і є джерелом.
    * **метадані** — усе з документа плюс `heading` (розділ) і `part`
      (номер порції в розділі, з 1).
    """
    title = metadata.get("title", source)
    chunks: list[Chunk] = []
    for heading, section_text in _sections(text):
        if len(section_text) <= CHUNK_SIZE:
            portions = [section_text]
        else:
            portions = _pack(_units(section_text), CHUNK_SIZE, CHUNK_OVERLAP)
        header = title if heading == "Вступ" else f"{title} — {heading}"
        for number, portion in enumerate(portions, start=1):
            chunks.append(Chunk(
                text=f"{header}\n{portion}",
                source=source,
                metadata={**metadata, "heading": heading, "part": number},
            ))
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    """Прочитати колекцію й повернути всі її фрагменти."""
    chunks: list[Chunk] = []
    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata))
    return chunks
