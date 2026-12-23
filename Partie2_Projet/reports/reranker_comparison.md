# Rapport comparatif des métriques de reranking — Yanmar 6LY3 (L2.5)

- **Jeu de test** : `./data/reranker_dataset/test.jsonl` (175 requêtes sur pages non vues à l'entraînement)
- **Pool par requête** : Top-12 candidats BM25

| Configuration | Modèle | nDCG@5 | MRR@10 | Recall@5 | Latence moy. (ms) |
|---|---|---:|---:|---:|---:|
| Sans reranker (Baseline BM25) | `Sans reranker (RRF uniquement)` | **0.3943** | **0.3704** | 0.4971 | 0.00 |
| Reranker initial (zéro-shot) | `Reranker initial (cross-encoder/ms-marco-MiniLM-L-6-v2)` | **0.3677** | **0.3573** | 0.4914 | 172.04 |
| Reranker adapté (fine-tuné Yanmar) | `Reranker adapté (reranker_yanmar_v1)` | **0.5413** | **0.5509** | 0.6343 | 154.91 |
