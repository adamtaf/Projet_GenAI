"""Module de Reranking Cross-Encoder (initial et adapté) sur MPS/CUDA/CPU — L2.2 & L2.4."""

from __future__ import annotations

import os
import socket
from typing import Literal

from huggingface_hub import try_to_load_from_cache
from sentence_transformers import CrossEncoder

from clip_embeddings import get_device

DEFAULT_BASE_RERANKER = os.environ.get(
    "MAINTIDOC_BASE_RERANKER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)
FALLBACK_LOCAL_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ADAPTED_RERANKER_DIR = os.environ.get(
    "MAINTIDOC_ADAPTED_RERANKER", "./models/reranker_yanmar_v1"
)

RerankerMode = Literal["none", "initial", "adapted"]


def _is_hf_model_cached(repo_id: str) -> bool:
    """Vérification instantanée du cache HuggingFace (aucun chargement en RAM)."""
    for filename in ("config.json", "model.safetensors", "pytorch_model.bin"):
        res = try_to_load_from_cache(repo_id, filename)
        if isinstance(res, str):
            return True
    return False


def resolve_base_reranker_name(preferred: str = DEFAULT_BASE_RERANKER) -> tuple[str, bool]:
    """Retourne (nom_modèle, local_files_only) sans charger de modèle inutile en mémoire."""
    if _is_hf_model_cached(preferred):
        return preferred, True

    if _is_hf_model_cached(FALLBACK_LOCAL_RERANKER):
        return FALLBACK_LOCAL_RERANKER, True

    try:
        socket.create_connection(("huggingface.co", 443), timeout=1.5).close()
        return preferred, False
    except OSError:
        return FALLBACK_LOCAL_RERANKER, True


class YanmarCrossEncoderReranker:
    """Reranker Cross-Encoder avec sélection dynamique : sans / initial / adapté."""

    def __init__(
        self,
        mode: RerankerMode = "adapted",
        base_model_name: str = DEFAULT_BASE_RERANKER,
        adapted_model_path: str = ADAPTED_RERANKER_DIR,
    ):
        self.device = get_device()
        self.requested_mode = mode
        self.base_model_name = base_model_name
        self.adapted_model_path = adapted_model_path
        self.model: CrossEncoder | None = None
        self.active_mode: str = "none"
        self.model_label: str = "Sans reranker (RRF uniquement)"

        if mode == "none":
            return

        if mode == "adapted" and os.path.isdir(adapted_model_path):
            try:
                self.model = CrossEncoder(
                    adapted_model_path,
                    device=self.device,
                    local_files_only=True,
                )
                self.active_mode = "adapted"
                self.model_label = f"Reranker adapté ({os.path.basename(adapted_model_path)})"
                return
            except Exception:
                pass

        # Mode initial ou repli rapide si le modèle adapté n'existe pas encore
        resolved, local_only = resolve_base_reranker_name(base_model_name)
        self.model = CrossEncoder(resolved, device=self.device, local_files_only=local_only)
        self.active_mode = "initial"
        self.model_label = f"Reranker initial ({resolved})"

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        """Réordonne les passages candidats selon le score Cross-Encoder."""
        if not candidates:
            return []
        if self.model is None or self.active_mode == "none":
            return candidates[:top_k]

        pairs = [(query, c.get("text", "")[:900]) for c in candidates]
        scores = self.model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False,
        )

        scored_candidates = []
        for cand, score in zip(candidates, scores):
            item = dict(cand)
            item["rerank_score"] = round(float(score), 4)
            scored_candidates.append(item)

        scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored_candidates[:top_k]
