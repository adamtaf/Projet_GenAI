"""Évaluation comparative des configurations de reranking (nDCG@5, MRR@10) — Livrable L2.5.

Compare sur le split test (`data/reranker_dataset/test.jsonl`) :
1. Sans reranker (ordre initial BM25 sur un pool de candidats par requête)
2. Reranker initial (Cross-Encoder pré-entraîné sans adaptation)
3. Reranker adapté (Cross-Encoder fine-tuné sur le manuel Yanmar 6LY3)
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter

import chromadb

from ingest import CHROMA_PATH, TEXT_COLLECTION_NAME
from reranker import ADAPTED_RERANKER_DIR, DEFAULT_BASE_RERANKER, YanmarCrossEncoderReranker

DATASET_TEST_PATH = "./data/reranker_dataset/test.jsonl"
REPORTS_DIR = "./reports"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _bm25_rank(query: str, chunks: list[dict], top_k: int = 12) -> list[dict]:
    """Classement lexical BM25 servant de baseline sans reranker et de générateur de candidats."""
    q_tokens = _tokenize(query)
    if not q_tokens:
        return chunks[:top_k]

    tokenized = [c["tokens"] for c in chunks]
    num_docs = len(chunks)
    avg_len = sum(len(t) for t in tokenized) / max(1, num_docs)
    df = Counter()
    for toks in tokenized:
        for t in set(toks):
            df[t] += 1

    k1, b = 1.5, 0.75
    scored = []
    for idx, toks in enumerate(tokenized):
        tf = Counter(toks)
        dlen = len(toks)
        score = 0.0
        for qt in q_tokens:
            if df[qt] == 0:
                continue
            idf = math.log((num_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            freq = tf.get(qt, 0)
            score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (dlen / avg_len)))
        scored.append((score, idx))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "id": chunks[idx]["id"],
            "page": chunks[idx]["page"],
            "text": chunks[idx]["text"],
            "bm25_score": round(score, 4),
        }
        for score, idx in scored[:top_k]
    ]


def compute_ndcg_at_k(ranked_ids: list[str], relevant_id: str, k: int = 5) -> float:
    """Calcule nDCG@k pour un pertinent binaire unique (IDCG@k = 1.0)."""
    for rank, cid in enumerate(ranked_ids[:k], start=1):
        if cid == relevant_id:
            return 1.0 / math.log2(rank + 1)
    return 0.0


def compute_mrr_at_k(ranked_ids: list[str], relevant_id: str, k: int = 10) -> float:
    """Calcule Reciprocal Rank @ k."""
    for rank, cid in enumerate(ranked_ids[:k], start=1):
        if cid == relevant_id:
            return 1.0 / rank
    return 0.0


def evaluate_all(
    test_path: str = DATASET_TEST_PATH,
    chroma_path: str = CHROMA_PATH,
    reports_dir: str = REPORTS_DIR,
) -> dict:
    if not os.path.exists(test_path):
        raise FileNotFoundError(
            f"Split test introuvable ({test_path}). Exécutez `python prepare_reranker_dataset.py`."
        )

    os.makedirs(reports_dir, exist_ok=True)

    client = chromadb.PersistentClient(path=chroma_path)
    col = client.get_collection(TEXT_COLLECTION_NAME)
    raw = col.get(include=["documents", "metadatas"])
    all_chunks = []
    for cid, text, meta in zip(raw["ids"], raw["documents"], raw["metadatas"]):
        all_chunks.append(
            {
                "id": cid,
                "page": str((meta or {}).get("page_label", "?")),
                "text": text,
                "tokens": _tokenize(text),
            }
        )

    with open(test_path, "r", encoding="utf-8") as f:
        test_rows = [json.loads(line) for line in f]

    # Préparation des pools de candidats (top-12 BM25 + positif garanti dans le pool)
    eval_cases = []
    for row in test_rows:
        pos_id = row["positive_id"]
        pool = _bm25_rank(row["query"], all_chunks, top_k=12)
        if not any(c["id"] == pos_id for c in pool):
            pool[-1] = {
                "id": pos_id,
                "page": row["positive_page"],
                "text": row["positive_text"],
                "bm25_score": 0.0,
            }
        eval_cases.append({"query": row["query"], "positive_id": pos_id, "pool": pool})

    configs = [
        ("sans_reranker", "Sans reranker (Baseline BM25)", "none"),
        ("reranker_initial", "Reranker initial (zéro-shot)", "initial"),
        ("reranker_adapte", "Reranker adapté (fine-tuné Yanmar)", "adapted"),
    ]

    results = {}
    for key, label, mode in configs:
        reranker = YanmarCrossEncoderReranker(
            mode=mode,  # type: ignore[arg-type]
            base_model_name=DEFAULT_BASE_RERANKER,
            adapted_model_path=ADAPTED_RERANKER_DIR,
        )
        ndcg5_list = []
        mrr10_list = []
        recall5_list = []
        latencies_ms = []

        for case in eval_cases:
            t0 = time.perf_counter()
            ranked = reranker.rerank(case["query"], case["pool"], top_k=10)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            ranked_ids = [c["id"] for c in ranked]
            pos_id = case["positive_id"]
            ndcg5_list.append(compute_ndcg_at_k(ranked_ids, pos_id, k=5))
            mrr10_list.append(compute_mrr_at_k(ranked_ids, pos_id, k=10))
            recall5_list.append(1.0 if pos_id in ranked_ids[:5] else 0.0)

        n = max(1, len(eval_cases))
        results[key] = {
            "label": label,
            "model_detail": reranker.model_label,
            "num_queries": len(eval_cases),
            "nDCG@5": round(sum(ndcg5_list) / n, 4),
            "MRR@10": round(sum(mrr10_list) / n, 4),
            "Recall@5": round(sum(recall5_list) / n, 4),
            "avg_latency_ms": round(sum(latencies_ms) / n, 2),
        }

    metrics_path = os.path.join(reports_dir, "reranker_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Génération du rapport Markdown L2.5
    md_lines = [
        "# Rapport comparatif des métriques de reranking — Yanmar 6LY3 (L2.5)",
        "",
        f"- **Jeu de test** : `{test_path}` ({len(eval_cases)} requêtes sur pages non vues à l'entraînement)",
        "- **Pool par requête** : Top-12 candidats BM25",
        "",
        "| Configuration | Modèle | nDCG@5 | MRR@10 | Recall@5 | Latence moy. (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key in ("sans_reranker", "reranker_initial", "reranker_adapte"):
        r = results[key]
        md_lines.append(
            f"| {r['label']} | `{r['model_detail']}` | **{r['nDCG@5']:.4f}** | **{r['MRR@10']:.4f}** | {r['Recall@5']:.4f} | {r['avg_latency_ms']:.2f} |"
        )

    md_path = os.path.join(reports_dir, "reranker_comparison.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n".join(md_lines))
    return results


if __name__ == "__main__":
    evaluate_all()
