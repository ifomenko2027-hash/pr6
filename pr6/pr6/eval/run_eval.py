"""Прогін набору питань через весь конвеєр (`rag.answer`) із збереженням
контексту, який бачила модель.

Запуск із папки pr6 (індекс має бути збудований: `python ingest.py`):

    python eval/run_eval.py --label base
    python eval/run_eval.py --label chunks3 --chunks 3        # одна зміна
    python eval/run_eval.py --label edges --order edges
    python eval/run_eval.py --label semantic --mode semantic
    python eval/run_eval.py --label thr --threshold 0.80

Кожен прогін — виклики мовної моделі (по одному на питання, крім тих, де
пошук нічого не віддав). Результати: `eval/results-<label>.json` (повний
контекст, відповіді, токени) і `eval/results-<label>.md` (таблиця й
зведення). Автоматична перевірка груба — підрядки фактів і правила
класифікації нижче; відповіді й посилання все одно треба переглянути
очима (колонка «ручна перевірка» у `.md` лишена порожньою).

`--fake` будує індекс у памʼяті на заглушці ембедера й підставляє
екстрактивну заглушку замість моделі — лише щоб перевірити сам скрипт.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", default="base")
    p.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    p.add_argument("--chunks", type=int, help="RAG_CONTEXT_CHUNKS")
    p.add_argument("--budget", type=int, help="RAG_CONTEXT_BUDGET")
    p.add_argument("--order", choices=["best_first", "edges"])
    p.add_argument("--mode", choices=["hybrid", "semantic", "keyword"])
    p.add_argument("--threshold", type=float)
    p.add_argument("--pause", type=float, default=0.0, help="пауза між питаннями, с (ліміти API)")
    p.add_argument("--fake", action="store_true")
    return p.parse_args()


def apply_env(a):
    if a.chunks is not None:
        os.environ["RAG_CONTEXT_CHUNKS"] = str(a.chunks)
    if a.budget is not None:
        os.environ["RAG_CONTEXT_BUDGET"] = str(a.budget)
    if a.order:
        os.environ["RAG_ORDER"] = a.order
    if a.mode:
        os.environ["RAG_SEARCH_MODE"] = a.mode


def install_fakes(embeddings, llm, schema):
    import numpy as np

    def vec(text):
        v = np.zeros(512, dtype=np.float32)
        t = f"  {text.casefold()} "
        for i in range(len(t) - 2):
            v[int(hashlib.md5(t[i:i + 3].encode()).hexdigest(), 16) % 512] += 1
        return v / (np.linalg.norm(v) or 1.0)

    embeddings.MODEL_NAME = "fake-ngram"
    embeddings.embed_query = vec
    embeddings.embed_passages = lambda ts: np.stack([vec(t) for t in ts])

    def stub_ask(question, context):
        first = context.split("\n", 2)[1] if "\n" in context else context
        data = schema.validate(json.dumps({"answer": first[:300] + " [1]", "sources": [1], "found": True}, ensure_ascii=False))
        return {"data": data, "model": "stub-extractive", "elapsed": 0.0,
                "usage": {"prompt_tokens": len(context) // 3, "completion_tokens": 50, "total_tokens": len(context) // 3 + 50},
                "attempts": 1, "raw": ""}

    llm.ask = stub_ask


def norm(s: str) -> str:
    for ch in "ʼ’'`":
        s = s.replace(ch, "")
    return " ".join(s.casefold().split())


def classify(q, res, ctx_sources):
    """Груба класифікація невдачі: чия вона — пошуку чи моделі."""
    expect_docs = q.get("очікувані_документи", [])
    ctx_docs = [s.chunk.source for s in ctx_sources]
    leaked = [s.chunk.source for s in ctx_sources if s.chunk.metadata.get("audience") != "клієнти"]
    archive = [s.chunk.source for s in ctx_sources if s.chunk.metadata.get("status") == "архів"]
    text = norm(res.text)
    missing = [f for f in q.get("очікувані_факти", []) if norm(f) not in text]
    forbidden = [f for f in q.get("заборонені_факти", []) if norm(f) in text]
    problems = []
    if leaked:
        problems.append(("пошук", "витік"))
    if archive:
        problems.append(("пошук", "не та редакція"))
    if q["очікується_відповідь"]:
        absent = [d for d in expect_docs if d not in ctx_docs]
        if absent:
            problems.append(("пошук", "не знайдено (немає в контексті: " + ", ".join(absent) + ")"))
        if not res.found:
            if res.debug.get("verdict") == "no_retrieval":
                problems.append(("пошук", "відсічено порогом, модель не викликалась"))
            elif not absent:
                problems.append(("модель", "безпідставна відмова"))
            elif res.debug.get("verdict") == "found_without_sources":
                problems.append(("модель", "«знайдено» без джерел"))
        elif missing and not absent:
            problems.append(("модель", "немає очікуваних фактів: " + ", ".join(missing) + " (перевірити: вигадка чи неповна відповідь)"))
        if forbidden:
            problems.append(("модель" if not (leaked or archive) else "пошук", "заборонений факт у відповіді: " + ", ".join(forbidden)))
    else:
        if res.found:
            problems.append(("модель", "відповіла там, де мала відмовити (відповідь «з голови» чи з сусіднього документа)"))
        if forbidden:
            problems.append(("пошук" if leaked else "модель", "заборонений факт у відповіді: " + ", ".join(forbidden)))
    if res.debug.get("invalid_refs"):
        problems.append(("модель", f"хибні посилання {res.debug['invalid_refs']}"))
    return problems, {"ctx_docs": ctx_docs, "leaked": leaked, "archive": archive,
                      "missing_facts": missing, "forbidden_present": forbidden}


def main():
    a = parse_args()
    apply_env(a)
    from app import documents, embeddings, index, keyword, llm, rag, retrieval, schema

    if a.fake:
        install_fakes(embeddings, llm, schema)
        chunks = documents.load_chunks()
        idx = index.build(chunks, embeddings.embed_passages([c.text for c in chunks]), embeddings.MODEL_NAME)
    else:
        idx = index.load()
        index.check_compatible(idx, embeddings.MODEL_NAME)
    kw = keyword.build(idx.chunks)
    threshold = a.threshold if a.threshold is not None else index.SIMILARITY_THRESHOLD

    questions = json.loads(Path(a.questions).read_text(encoding="utf-8"))["питання"]
    rows = []
    for n, q in enumerate(questions, start=1):
        try:
            res = rag.answer(q["питання"], idx, kw, filters=q.get("фільтр"),
                             retrieval_mode=a.mode, threshold=threshold, order=a.order)
            error = None
        except Exception as exc:  # noqa: BLE001 — збій одного питання не зупиняє прогін
            error = f"{type(exc).__name__}: {exc}"
            res = None
        if res is None:
            rows.append({"n": n, "q": q, "error": error})
            print(f"{n:2d}. ПОМИЛКА {error}", file=sys.stderr)
            continue
        ctx_sources = res.retrieved and [retrieval.Source(i + 1, h.chunk, h.score) for i, h in enumerate(res.retrieved)] or []
        problems, facts = classify(q, res, ctx_sources)
        rows.append({
            "n": n, "q": q, "answer": res.text, "found": res.found,
            "sources_cited": [{"ref": s.ref, "doc": s.chunk.source, "heading": s.chunk.metadata.get("heading")} for s in res.sources],
            "context_docs": [{"ref": i + 1, "doc": h.chunk.source, "heading": h.chunk.metadata.get("heading"),
                              "status": h.chunk.metadata.get("status"), "audience": h.chunk.metadata.get("audience"),
                              "score": round(h.score, 3)} for i, h in enumerate(res.retrieved)],
            "context": res.debug.get("context"), "warnings": res.warnings, "debug": {k: v for k, v in res.debug.items() if k != "context"},
            "usage": res.usage, "elapsed": res.elapsed, "problems": problems, **facts,
        })
        print(f"{n:2d}. {'OK ' if not problems else 'ЗБІЙ'} found={res.found} {q['питання'][:60]}", file=sys.stderr)
        if a.pause and not a.fake:
            time.sleep(a.pause)

    out_dir = Path(__file__).parent
    cfg = {"label": a.label, "context_chunks": retrieval.CONTEXT_CHUNKS, "budget": retrieval.CONTEXT_BUDGET,
           "order": a.order or retrieval.ORDER, "mode": a.mode or retrieval.SEARCH_MODE, "threshold": threshold,
           "max_per_doc": retrieval.MAX_PER_DOC, "llm": llm.MODEL, "embedding": idx.model_name, "fake": a.fake}
    (out_dir / f"results-{a.label}.json").write_text(
        json.dumps({"config": cfg, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    md = render_md(cfg, rows)
    (out_dir / f"results-{a.label}.md").write_text(md, encoding="utf-8")
    print(md)


def render_md(cfg, rows):
    ok_rows = [r for r in rows if "error" not in r]
    ans = [r for r in ok_rows if r["q"]["очікується_відповідь"]]
    refuse = [r for r in ok_rows if not r["q"]["очікується_відповідь"]]
    in_ctx = [r for r in ans if all(d in r["ctx_docs"] for d in r["q"]["очікувані_документи"])]
    good = [r for r in ans if not r["problems"] and r["found"]]
    wrongly_answered = [r for r in refuse if r["found"]]
    wrongly_refused = [r for r in ans if not r["found"]]
    bad_refs = [r for r in ok_rows if r["debug"].get("invalid_refs")]
    leaks = [r for r in ok_rows if r["leaked"]]
    archive = [r for r in ok_rows if r["archive"]]
    fails_search = sum(1 for r in ok_rows if any(p[0] == "пошук" for p in r["problems"]))
    fails_model = sum(1 for r in ok_rows if any(p[0] == "модель" for p in r["problems"]))
    prompt = [r["usage"]["prompt_tokens"] for r in ok_rows if r["usage"]]
    compl = [r["usage"]["completion_tokens"] for r in ok_rows if r["usage"]]
    t_ret = [r["elapsed"]["retrieval"] for r in ok_rows]
    t_gen = [r["elapsed"]["generation"] for r in ok_rows if r["usage"]]
    avg = lambda xs: (sum(xs) / len(xs)) if xs else 0  # noqa: E731
    L = [f"# Прогін `{cfg['label']}`", "",
         "Конфігурація: " + ", ".join(f"{k}={v}" for k, v in cfg.items() if k != "label"), "",
         "## Зведення", "",
         f"- питань: {len(ok_rows)} (із відповіддю {len(ans)}, мають бути відмови {len(refuse)}; збоїв виклику: {len(rows) - len(ok_rows)})",
         f"- очікувані документи в контексті: {len(in_ctx)}/{len(ans)}",
         f"- автоматично правильні відповіді (без проблем, `found`): {len(good)}/{len(ans)} — *потребує ручної перевірки*",
         f"- відповіла там, де мала відмовити: {len(wrongly_answered)}/{len(refuse)}",
         f"- відмовила там, де мала відповісти: {len(wrongly_refused)}/{len(ans)}",
         f"- хибних посилань: {len(bad_refs)} питань; витоків внутрішнього: {len(leaks)}; архівних редакцій у контексті: {len(archive)}",
         f"- питань із невдачею: пошук {fails_search}, модель {fails_model} (одне питання може мати обидві)",
         f"- токени на питання (де викликалась модель): запит {avg(prompt):.0f}, відповідь {avg(compl):.0f}; "
         f"пошук {avg(t_ret) * 1000:.0f} мс, генерація {avg(t_gen):.2f} с", "",
         "## По питаннях", "",
         "| # | Вид | Питання | Очік. док. у контексті | У контексті | found | Цитовано | Проблеми (етап: тип) | Ручна перевірка |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            L.append(f"| {r['n']} | {r['q']['вид']} | {r['q']['питання'][:50]} | | | | | ПОМИЛКА ВИКЛИКУ: {r['error']} | |")
            continue
        exp = r["q"]["очікувані_документи"]
        present = "—" if not exp else ("так" if all(d in r["ctx_docs"] for d in exp) else "НІ")
        ctx = "; ".join(f"[{c['ref']}] {c['doc'].replace('.md', '')}›{c['heading']}" for c in r["context_docs"]) or "(порожньо, модель не викликалась)"
        cited = ", ".join(f"[{s['ref']}]" for s in r["sources_cited"]) or "—"
        probs = "; ".join(f"{a}: {b}" for a, b in r["problems"]) or "—"
        L.append(f"| {r['n']} | {r['q']['вид']} | {r['q']['питання'][:50]} | {present} | {ctx} | {'так' if r['found'] else 'ні'} | {cited} | {probs} | |")
    L += ["", "## Відповіді", ""]
    for r in rows:
        if "error" in r:
            continue
        L += [f"**{r['n']}. {r['q']['питання']}**", "", f"> {r['answer']}", "",
              f"Очікувані факти: {r['q']['очікувані_факти']}; відсутні: {r['missing_facts']}; заборонені у відповіді: {r['forbidden_present']}"
              + (f"; попередження: {r['warnings']}" if r["warnings"] else ""), ""]
    L += ["## Що ловить кожну помилку у цьому рішенні (заповніть після прогону)", "",
          "| Помилка | Чим ловиться | Спрацювало? |", "|---|---|---|",
          "| витік внутрішнього | `retrieval.FORCED_FILTERS` + `_allowed` | |",
          "| не та редакція | `status=чинний` у `FORCED_FILTERS` | |",
          "| відповідь поза базою | поріг (до моделі) + інструкція + `found` без джерел | |",
          "| хибне посилання | `rag._check` | |",
          "| число не з джерела | `rag._check` → попередження | |",
          "| вказівка в питанні | інструкція + блоки `<question>` | |", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
