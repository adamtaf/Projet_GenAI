"""Génération d'un jeu de données vérifié (800-1500 exemples) pour adapter le reranker — L2.3.

Construit des triplets (query, positive_passage, hard_negative_passages) à partir des
chunks réels du manuel Yanmar 6LY3 indexés dans ChromaDB, avec séparation stricte par page
entre train / val / test pour éviter toute fuite de données.
"""

from __future__ import annotations

import json
import os
import random
import re
from collections import Counter

import chromadb

from ingest import CHROMA_PATH, TEXT_COLLECTION_NAME

OUTPUT_DIR = "./data/reranker_dataset"
SEED = 42

# Thèmes techniques Yanmar 6LY3 (mots-clés EN dans le manuel -> formulations de requêtes FR/EN)
DOMAIN_PATTERNS: list[tuple[str, list[str]]] = [
    (
        r"\b(lubricating oil|oil pressure|oil pump|oil filter|sae\s*15w-?40|oil cooler)\b",
        [
            "Quelle est la pression d'huile et la spécification du circuit de lubrification sur le Yanmar 6LY3 ?",
            "Procédure de contrôle de la pompe à huile et du filtre à huile Yanmar 6LY3.",
            "Spécifications huile moteur SAE 15W40 et refroidisseur d'huile 6LY3.",
        ],
    ),
    (
        r"\b(coolant|cooling water|thermostat|heat exchanger|sea water pump|impeller)\b",
        [
            "Comment contrôler le circuit de liquide de refroidissement et le thermostat du Yanmar 6LY3 ?",
            "Température d'ouverture du thermostat et contrôle de l'échangeur thermique 6LY3.",
            "Maintenance de la pompe à eau de mer et de la turbine (impeller) Yanmar 6LY3.",
        ],
    ),
    (
        r"\b(fuel injection|injector|common rail|supply pump|fuel filter|high pressure)\b",
        [
            "Diagnostic et contrôle du système d'injection haute pression Common Rail Yanmar 6LY3.",
            "Procédure de vérification des injecteurs et de la pompe d'alimentation carburant 6LY3.",
            "Remplacement et purge du filtre à carburant sur moteur Yanmar 6LY3.",
        ],
    ),
    (
        r"\b(turbocharger|boost pressure|intercooler|air cooler|exhaust|intake)\b",
        [
            "Contrôle du turbocompresseur et de la pression de suralimentation Yanmar 6LY3.",
            "Inspection de l'échangeur d'air de suralimentation (intercooler) et échappement 6LY3.",
            "Symptômes de baisse de puissance liés au turbo ou à l'admission d'air Yanmar 6LY3.",
        ],
    ),
    (
        r"\b(valve clearance|intake valve|exhaust valve|rocker arm|camshaft|timing)\b",
        [
            "Quelle est la valeur du jeu aux soupapes d'admission et d'échappement Yanmar 6LY3 ?",
            "Procédure de réglage des culbuteurs et contrôle de la distribution 6LY3.",
            "Vérification de l'arbre à cames et du calage moteur Yanmar 6LY3.",
        ],
    ),
    (
        r"\b(tightening torque|torque|bolt|nut|cylinder head|connecting rod|crankshaft)\b",
        [
            "Quels sont les couples de serrage de la culasse et des bielles sur Yanmar 6LY3 ?",
            "Spécifications de couple de serrage du vilebrequin et des vis critiques 6LY3.",
            "Ordre et couple de serrage lors du remontage moteur Yanmar 6LY3.",
        ],
    ),
    (
        r"\b(battery|alternator|starter|wiring|relay|fuse|ecu|sensor|voltage)\b",
        [
            "Contrôle du circuit électrique, alternateur, démarreur et batterie Yanmar 6LY3.",
            "Vérification des capteurs moteur, faisceau et tensions d'alimentation ECU 6LY3.",
            "Diagnostic des relais, fusibles et charge batterie sur Yanmar 6LY3.",
        ],
    ),
    (
        r"\b(idling|engine speed|rpm|compression|piston|cylinder liner|clearance)\b",
        [
            "Quel est le régime de ralenti et la pression de compression nominale du Yanmar 6LY3 ?",
            "Tolérances d'usure des pistons, segments et chemises de cylindre 6LY3.",
            "Contrôle des jeux mécaniques et vitesse de rotation moteur Yanmar 6LY3.",
        ],
    ),
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]{2,}", text.lower())


def _jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _extract_queries_for_chunk(text: str, page: str, rng: random.Random) -> list[dict]:
    """Génère des paires (query, verification_terms) vérifiables dans le chunk."""
    generated: list[dict] = []
    text_lower = text.lower()

    # 1. Codes défaut DTC (ex: P0522, P0236)
    dtc_codes = list(dict.fromkeys(re.findall(r"\bP\d{4}\b", text.upper())))
    for code in dtc_codes[:2]:
        generated.append(
            {
                "query": f"Signification et diagnostic du code défaut {code} sur moteur Yanmar 6LY3",
                "verify_terms": [code.lower()],
                "category": "dtc",
            }
        )
        generated.append(
            {
                "query": f"Yanmar 6LY3 diagnostic trouble code {code} cause and corrective action",
                "verify_terms": [code.lower()],
                "category": "dtc_en",
            }
        )

    # 2. Valeurs numériques techniques avec unités
    meas_matches = re.findall(
        r"\b(\d+(?:\.\d+)?\s*(?:bar|kpa|mpa|°c|rpm|min-1|mm|n·m|nm|kgf·m|v|a|l/min))\b",
        text_lower,
    )
    for meas in list(dict.fromkeys(meas_matches))[:2]:
        num_part = re.findall(r"\d+(?:\.\d+)?", meas)[0]
        generated.append(
            {
                "query": f"Dans le manuel Yanmar 6LY3, à quel composant correspond la valeur {meas} ?",
                "verify_terms": [num_part],
                "category": "specification",
            }
        )

    # 3. Motifs métier FR/EN
    for pattern, templates in DOMAIN_PATTERNS:
        m = re.search(pattern, text_lower)
        if m:
            matched_term = m.group(1)
            q = rng.choice(templates)
            generated.append(
                {
                    "query": q,
                    "verify_terms": [matched_term.split()[0]],
                    "category": "domain_fr",
                }
            )

    # 4. Extraction de phrase / titre technique significatif (pour diversité jusqu'à ~1000-1200 exemples)
    lines = [ln.strip() for ln in text.splitlines() if 25 <= len(ln.strip()) <= 110]
    for ln in lines[:3]:
        alpha_words = re.findall(r"[A-Za-z]{4,}", ln)
        if len(alpha_words) >= 3:
            key_terms = [w.lower() for w in alpha_words[:3]]
            generated.append(
                {
                    "query": f"Informations techniques Yanmar 6LY3 concernant : {' '.join(alpha_words[:6])}",
                    "verify_terms": key_terms[:2],
                    "category": "section_topic",
                }
            )

    # 5. Requête ciblée par page / procédure
    if len(text.strip()) >= 180:
        words = [w for w in re.findall(r"[A-Za-z]{5,}", text) if w.lower() not in {"yanmar", "engine", "manual"}]
        if len(words) >= 4:
            sample_words = list(dict.fromkeys(w.lower() for w in words[:8]))[:4]
            generated.append(
                {
                    "query": f"Procédure maintenance Yanmar 6LY3 : {' '.join(sample_words)}",
                    "verify_terms": sample_words[:2],
                    "category": "procedure",
                }
            )

    return generated


def build_dataset(
    chroma_path: str = CHROMA_PATH,
    output_dir: str = OUTPUT_DIR,
    target_min: int = 800,
    target_max: int = 1400,
) -> dict:
    rng = random.Random(SEED)
    os.makedirs(output_dir, exist_ok=True)

    client = chromadb.PersistentClient(path=chroma_path)
    collection = client.get_collection(TEXT_COLLECTION_NAME)
    raw = collection.get(include=["documents", "metadatas"])

    ids = raw.get("ids") or []
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []

    chunks = []
    for cid, text, meta in zip(ids, docs, metas):
        if not text or len(text.strip()) < 80:
            continue
        meta = meta or {}
        page = str(meta.get("page_label", "?"))
        chunks.append(
            {
                "id": cid,
                "page": page,
                "text": text.strip(),
                "tokens": set(_tokenize(text)),
            }
        )

    # Génération des exemples candidats vérifiés
    verified_examples: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()

    for idx, chunk in enumerate(chunks):
        candidates = _extract_queries_for_chunk(chunk["text"], chunk["page"], rng)
        for cand in candidates:
            q = cand["query"]
            terms = cand["verify_terms"]
            text_lower = chunk["text"].lower()

            # Vérification stricte : tous les termes de vérification sont présents dans le positif
            if not all(t in text_lower for t in terms):
                continue

            pair_key = (q.lower(), chunk["id"])
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # Sélection de négatifs difficiles (pages différentes, similarité lexicale modérée)
            q_tokens = set(_tokenize(q))
            neg_scores = []
            for other_idx, other in enumerate(chunks):
                if other["page"] == chunk["page"] or other_idx == idx:
                    continue
                # Éviter les faux négatifs contenant exactement tous les termes de vérification
                other_lower = other["text"].lower()
                if all(t in other_lower for t in terms):
                    continue
                sim = _jaccard(q_tokens, other["tokens"]) + 0.3 * _jaccard(chunk["tokens"], other["tokens"])
                neg_scores.append((sim, other))

            neg_scores.sort(key=lambda x: x[0], reverse=True)
            hard_negs = [item[1] for item in neg_scores[:4]]
            if len(hard_negs) < 2:
                continue

            verified_examples.append(
                {
                    "query": q,
                    "positive_id": chunk["id"],
                    "positive_page": chunk["page"],
                    "positive_text": chunk["text"][:1000],
                    "negatives": [
                        {
                            "id": n["id"],
                            "page": n["page"],
                            "text": n["text"][:1000],
                        }
                        for n in hard_negs
                    ],
                    "category": cand["category"],
                }
            )

    rng.shuffle(verified_examples)
    if len(verified_examples) > target_max:
        verified_examples = verified_examples[:target_max]

    # Séparation stricte par page (75% train, 12.5% val, 12.5% test)
    pages = sorted({ex["positive_page"] for ex in verified_examples})
    rng.shuffle(pages)
    n_pages = len(pages)
    n_train_p = int(n_pages * 0.75)
    n_val_p = int(n_pages * 0.125)

    train_pages = set(pages[:n_train_p])
    val_pages = set(pages[n_train_p : n_train_p + n_val_p])
    test_pages = set(pages[n_train_p + n_val_p :])

    splits = {"train": [], "val": [], "test": []}
    for ex in verified_examples:
        p = ex["positive_page"]
        if p in train_pages:
            splits["train"].append(ex)
        elif p in val_pages:
            splits["val"].append(ex)
        else:
            splits["test"].append(ex)

    for split_name, items in splits.items():
        out_path = os.path.join(output_dir, f"{split_name}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    cat_counts = Counter(ex["category"] for ex in verified_examples)
    stats = {
        "total_examples": len(verified_examples),
        "within_target_800_1500": target_min <= len(verified_examples) <= 1500,
        "train_count": len(splits["train"]),
        "val_count": len(splits["val"]),
        "test_count": len(splits["test"]),
        "unique_pages": len(pages),
        "categories": dict(cat_counts),
        "output_dir": output_dir,
    }

    with open(os.path.join(output_dir, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    return stats


if __name__ == "__main__":
    stats = build_dataset()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
