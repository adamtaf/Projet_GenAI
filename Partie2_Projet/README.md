# MAINTiDOC — Partie 2 + Partie 3 (Multimodalité, VLM, Reranker adapté & Orchestration MCP)

Ce dossier **`Partie2_Projet`** reprend l'intégralité de l'architecture **`Partie3_Projet`** (LangGraph, serveur MCP GMAO, approbation humaine HITL, signatures HMAC, idempotence) en y intégrant toutes les fonctionnalités de l'**Étape 2 — IA multimodale et fine-tuning** sur le manuel **Yanmar 6LY3** et avec accélération **Apple Silicon MPS** (`torch.backends.mps`).

## Livrables couverts

- **L2.1 — Module d'analyse d'images avec VLM (`vlm_analyzer.py`)** : Analyse structurée Pydantic (`AnalyseVisuelleVLM`) via **Qwen2.5-VL** (backend Ollama `qwen2.5vl:7b` / `qwen2.5vl:3b` ou HuggingFace MPS `Qwen/Qwen2.5-VL-3B-Instruct`), avec détection d'ambiguïté et questions de clarification.
- **L2.2 — Pipeline RAG multimodal (`clip_embeddings.py`, `ingest.py`, `rag_agent.py`)** :
  - Extraction des figures et schémas du PDF Yanmar (`extract_embedded_figures`)
  - Recherche **texte → image** et **image → image** avec encodeur multilingue compatible CLIP (`sentence-transformers/clip-ViT-B-32-multilingual-v1` + `openai/clip-vit-base-patch32` sur MPS)
  - Fusion hybride (`bge-m3` + `BM25` via RRF) + reranking Cross-Encoder
- **L2.3 — Jeu de données d'adaptation (`prepare_reranker_dataset.py`)** : 1 400 exemples vérifiés issus du manuel Yanmar 6LY3 (`data/reranker_dataset/train.jsonl`, `val.jsonl`, `test.jsonl`), séparés strictement par page.
- **L2.4 — Reranker adapté et versionné (`finetune_reranker.py`, `reranker.py`)** : Fine-tuning PyTorch sur MPS/CPU sauvegardé et versionné dans `models/reranker_yanmar_v1/`.
- **L2.5 — Rapport comparatif des métriques (`evaluate_reranker.py`)** : Comparaison **sans reranker**, **reranker initial** et **reranker adapté** sur `nDCG@5` et `MRR@10` (`reports/reranker_comparison.md` et `reports/reranker_metrics.json`).
- **L2.6 — Application V2+V3 (`app_p2.py`, `workflow_graph.py`)** : Sorties structurées Pydantic (`DiagnosticMultimodalResponse` avec citations, niveau de confiance, incertitudes et demandes de clarification) intégrées au workflow LangGraph + MCP.

## Exécution (100 % autonome dans `Partie2_Projet`)

```bash
cd Partie2_Projet
source .venv/bin/activate

# 1. (Optionnel) Ré-indexer le PDF Yanmar + figures intégrées
python ingest.py

# 2. Générer le jeu de données d'adaptation (800-1500 exemples)
python prepare_reranker_dataset.py

# 3. Adapter (fine-tuner) le reranker sur MPS
python finetune_reranker.py --epochs 2

# 4. Évaluer et comparer (nDCG@5, MRR@10)
python evaluate_reranker.py

# 5. Lancer le serveur MCP GMAO (Terminal 1)
python maintenance_mcp_server.py

# 6. Lancer l'application Streamlit (Terminal 2)
streamlit run app_p2.py
```
