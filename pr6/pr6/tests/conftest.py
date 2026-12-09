import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import documents, embeddings, index, keyword  # noqa: E402


def fake_vec(text: str) -> np.ndarray:
    v = np.zeros(256, dtype=np.float32)
    t = f"  {text.casefold()} "
    for i in range(len(t) - 2):
        v[int(hashlib.md5(t[i:i + 3].encode()).hexdigest(), 16) % 256] += 1
    return v / (np.linalg.norm(v) or 1)


@pytest.fixture(scope="session")
def built():
    chunks = documents.load_chunks()
    idx = index.build(chunks, np.stack([fake_vec(c.text) for c in chunks]), "fake")
    return idx, keyword.build(chunks)


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(embeddings, "MODEL_NAME", "fake")
    monkeypatch.setattr(embeddings, "embed_query", fake_vec)
