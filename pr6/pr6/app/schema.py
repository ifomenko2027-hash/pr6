"""Контракт відповіді моделі й його перевірка.

Схема — домовленість між моделлю та рештою застосунку, і вона не залежить
від провайдера. Тут перевіряється *форма*; чи існують названі номери серед
показаних моделі й чи не «знайшла» вона відповідь, не пославшись ні на що,
перевіряється в `app/rag.py` — це перевірка змісту.

Поля:

* `answer` — текст відповіді для клієнта (1–2000 символів);
* `sources` — номери фрагментів контексту, на які спирається відповідь
  (цілі ≥ 1, без повторів); порожній — лише коли `found = false`;
* `found` — чи є в наданих фрагментах відповідь. Це *заява моделі*;
  довіряти їй без перевірки кодом не можна.
"""

import json
import re

from jsonschema import Draft202012Validator

ANSWER_MAX = 2000

_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "minLength": 1, "maxLength": ANSWER_MAX},
        "sources": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "uniqueItems": True,
            "maxItems": 20,
        },
        "found": {"type": "boolean"},
    },
    "required": ["answer", "sources", "found"],
    "additionalProperties": False,
}
_VALIDATOR = Draft202012Validator(_SCHEMA)


class SchemaError(ValueError):
    """Відповідь моделі не відповідає контракту; текст — що саме не так."""


def output_schema() -> dict:
    """JSON Schema відповіді моделі (копія, змінювати можна)."""
    return json.loads(json.dumps(_SCHEMA))


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return match.group(1) if match else text


def validate(raw: str) -> dict:
    """Розібрати й перевірити сиру відповідь; повернути словник або
    підняти `SchemaError` з поясненням."""
    if not raw or not raw.strip():
        raise SchemaError("порожня відповідь моделі")
    try:
        data = json.loads(_strip_fences(raw))
    except json.JSONDecodeError as exc:
        raise SchemaError(f"відповідь не є JSON: {exc.msg} (позиція {exc.pos})") from exc
    errors = sorted(_VALIDATOR.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        where = "/".join(str(p) for p in e.path) or "корінь"
        raise SchemaError(f"не відповідає схемі: {where}: {e.message}")
    data["answer"] = data["answer"].strip()
    if not data["answer"]:
        raise SchemaError("поле answer порожнє")
    return data
