"""Adaptation (fine-tuning) d'un petit reranker multilingue sur MPS/CUDA/CPU — Livrable L2.4.

Entraîne un Cross-Encoder sur le jeu de données vérifié Yanmar 6LY3 (`train.jsonl` / `val.jsonl`)
avec une boucle PyTorch pure (AdamW + BCEWithLogitsLoss) compatible MPS et sans dépendance externe,
puis sauvegarde le modèle versionné dans `models/reranker_yanmar_v1`.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import torch
from sentence_transformers import CrossEncoder
from torch.utils.data import DataLoader, Dataset

from clip_embeddings import get_device
from reranker import ADAPTED_RERANKER_DIR, DEFAULT_BASE_RERANKER, resolve_base_reranker_name

DATASET_DIR = "./data/reranker_dataset"


class PairDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str, float]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        return self.pairs[idx]


def load_jsonl_pairs(path: str) -> list[tuple[str, str, float]]:
    """Charge un fichier JSONL et construit les paires (query, passage, label)."""
    pairs: list[tuple[str, str, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            query = row["query"]
            pairs.append((query, row["positive_text"], 1.0))
            for neg in row.get("negatives", [])[:2]:
                pairs.append((query, neg["text"], 0.0))
    return pairs


def _evaluate_val(model: CrossEncoder, val_pairs: list[tuple[str, str, float]], device: str) -> float:
    model.model.eval()
    correct = 0
    total = 0
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(val_pairs), batch_size):
            batch = val_pairs[i : i + batch_size]
            queries = [b[0] for b in batch]
            passages = [b[1] for b in batch]
            labels = torch.tensor([b[2] for b in batch], device=device)
            enc = model.tokenizer(
                queries,
                passages,
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(device)
            logits = model.model(**enc).logits.squeeze(-1)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += int((preds == labels).sum().item())
            total += len(batch)
    return correct / max(1, total)


def finetune(
    dataset_dir: str = DATASET_DIR,
    output_dir: str = ADAPTED_RERANKER_DIR,
    base_model: str | None = None,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 2e-5,
) -> dict:
    device = get_device()
    resolved_base, local_only = resolve_base_reranker_name(base_model or DEFAULT_BASE_RERANKER)
    print(f"Device sélectionné : {device} | Modèle de base : {resolved_base} (local={local_only})")

    train_path = os.path.join(dataset_dir, "train.jsonl")
    val_path = os.path.join(dataset_dir, "val.jsonl")
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Dataset introuvable ({train_path}). Exécutez d'abord `python prepare_reranker_dataset.py`."
        )

    train_pairs = load_jsonl_pairs(train_path)
    val_pairs = load_jsonl_pairs(val_path)
    print(f"Exemples d'entraînement : {len(train_pairs)} | Validation : {len(val_pairs)}")

    model = CrossEncoder(
        resolved_base,
        num_labels=1,
        max_length=384,
        device=device,
        local_files_only=local_only,
    )

    loader = DataLoader(PairDataset(train_pairs), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    os.makedirs(output_dir, exist_ok=True)
    best_val_acc = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.model.train()
        total_loss = 0.0
        for queries, passages, labels in loader:
            enc = model.tokenizer(
                list(queries),
                list(passages),
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(device)
            targets = labels.to(device=device, dtype=torch.float32)

            optimizer.zero_grad()
            logits = model.model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(loader))
        val_acc = _evaluate_val(model, val_pairs, device)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_acc": round(val_acc, 4)})
        print(f"Époque {epoch}/{epochs} — loss={avg_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            model.save(output_dir)

    metadata = {
        "version": "v1",
        "base_model": resolved_base,
        "device": device,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "best_val_acc": round(best_val_acc, 4),
        "history": history,
        "output_dir": output_dir,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(output_dir, "training_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\nReranker adapté sauvegardé dans : {output_dir}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tuning du reranker Yanmar 6LY3")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--base-model", type=str, default=None)
    args = parser.parse_args()

    meta = finetune(
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
