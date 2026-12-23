"""Module d'analyse d'images par VLM à poids ouverts (Qwen2.5-VL) — Livrable L2.1.

Prend en charge :
1. Backend Ollama (par défaut : ``qwen2.5vl:7b`` ou ``qwen2.5vl:3b``)
2. Backend HuggingFace local sur Apple Silicon MPS (``Qwen/Qwen2.5-VL-3B-Instruct`` / ``7B``)
3. Sortie structurée Pydantic : composant identifié, anomalies, mots-clés et ambiguïtés.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.request
from typing import Literal

import torch
from PIL import Image
from pydantic import BaseModel, Field

from clip_embeddings import get_device

DEFAULT_VLM_OLLAMA_MODEL = os.environ.get("MAINTIDOC_VLM_MODEL", "qwen2.5vl:7b")
DEFAULT_VLM_HF_MODEL = os.environ.get("MAINTIDOC_VLM_HF_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


class AnalyseVisuelleVLM(BaseModel):
    """Résultat structuré de l'analyse visuelle d'une photographie ou d'un schéma."""

    composant_identifie: str = Field(
        default="Non identifié",
        description="Nom du composant ou sous-ensemble Yanmar 6LY3 visible sur l'image.",
    )
    description_technique: str = Field(
        default="",
        description="Description technique précise de l'image en français.",
    )
    anomalies_visuelles: list[str] = Field(
        default_factory=list,
        description="Anomalies observées (fuite, corrosion, fissure, voyant, valeur jauge, code DTC).",
    )
    mots_cles_recherche: list[str] = Field(
        default_factory=list,
        description="Mots-clés techniques anglais/français pour enrichir la recherche documentaire.",
    )
    ambiguite_detectee: bool = Field(
        default=False,
        description="True si l'image est floue, trop sombre, cadrée trop serré ou ambiguë.",
    )
    raison_ambiguite: str = Field(
        default="",
        description="Explication de l'ambiguïté visuelle éventuelle.",
    )
    questions_clarification: list[str] = Field(
        default_factory=list,
        description="Questions précises à poser au technicien en cas d'ambiguïté.",
    )
    confiance: Literal["eleve", "moyen", "faible"] = Field(
        default="moyen",
        description="Niveau de confiance de l'identification visuelle.",
    )
    backend_utilise: str = Field(
        default="non_execute",
        description="Identifiant du backend VLM utilisé.",
    )


_VLM_SYSTEM_PROMPT = """Tu es un expert en maintenance navale spécialisé sur le moteur diesel Yanmar 6LY3.
Analyse l'image fournie (photographie d'équipement, pièce mécanique, tableau de bord ou schéma technique)
et réponds UNIQUEMENT en JSON valide respectant exactement ce schéma :
{
  "composant_identifie": "string",
  "description_technique": "string (en français, factuel, sans inventer de référence)",
  "anomalies_visuelles": ["string"],
  "mots_cles_recherche": ["3 à 6 mots-clés techniques en anglais et français"],
  "ambiguite_detectee": true/false,
  "raison_ambiguite": "string (vide si aucune ambiguïté)",
  "questions_clarification": ["string (questions utiles si ambigu ou incomplet)"],
  "confiance": "eleve" | "moyen" | "faible"
}
Règles strictes :
- Si l'image est floue, trop partielle ou ne permet pas d'identifier avec certitude le composant, mets "ambiguite_detectee": true, "confiance": "faible" et pose des "questions_clarification" concrètes.
- Ne fabrique jamais de numéro de page ni de valeur non lisible sur l'image."""


def _encode_image_base64(image_path: str, max_side: int = 1024) -> tuple[str, str]:
    """Redimensionne l'image (max 1024px) en JPEG pour accélérer nettement Qwen2.5-VL."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8"), "jpeg"


def _ollama_model_installed(model_name: str, base_url: str = OLLAMA_BASE_URL) -> bool:
    """Vérifie en <1s si le modèle VLM est réellement installé dans Ollama."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=1.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        names = [m.get("name", "") for m in payload.get("models", [])]
        target = model_name.strip().lower()
        return any(n.lower() == target or n.lower().startswith(f"{target}:") for n in names)
    except Exception:
        return False


def _extract_json_block(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


class VLMImageAnalyzer:
    """Analyseur multimodal d'images s'appuyant sur Qwen2.5-VL (Ollama ou HuggingFace MPS)."""

    def __init__(
        self,
        backend: str = "ollama",
        ollama_model: str = DEFAULT_VLM_OLLAMA_MODEL,
        hf_model: str = DEFAULT_VLM_HF_MODEL,
    ):
        self.backend = backend
        self.ollama_model = ollama_model
        self.hf_model = hf_model
        self.device = get_device()
        self._hf_model = None
        self._hf_processor = None

    def _analyze_with_ollama(self, image_path: str, question: str) -> AnalyseVisuelleVLM:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_ollama import ChatOllama

        if not _ollama_model_installed(self.ollama_model, OLLAMA_BASE_URL):
            raise RuntimeError(
                f"Modèle VLM '{self.ollama_model}' non installé dans Ollama "
                f"(lancez : ollama pull {self.ollama_model})."
            )

        img_b64, mime = _encode_image_base64(image_path, max_side=1024)

        llm = ChatOllama(
            model=self.ollama_model,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
            num_ctx=2048,
            num_predict=350,
            keep_alive="15m",
            client_kwargs={"timeout": 45.0},
        )
        user_text = (
            f"Question du technicien : {question}\n"
            "Analyse cette image et retourne uniquement le JSON structuré demandé."
        )
        messages = [
            SystemMessage(content=_VLM_SYSTEM_PROMPT),
            HumanMessage(
                content=[
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{img_b64}"}},
                ]
            ),
        ]
        response = llm.invoke(messages)
        content = response.content if isinstance(response.content, str) else str(response.content)
        data = _extract_json_block(content)
        data["backend_utilise"] = f"ollama:{self.ollama_model}"
        return AnalyseVisuelleVLM(**data)

    def _load_hf_vlm(self):
        if self._hf_model is not None and self._hf_processor is not None:
            return self._hf_model, self._hf_processor

        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self._hf_processor = AutoProcessor.from_pretrained(self.hf_model)
        self._hf_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.hf_model,
            torch_dtype=dtype,
        ).to(self.device)
        self._hf_model.eval()
        return self._hf_model, self._hf_processor

    def _analyze_with_hf_mps(self, image_path: str, question: str) -> AnalyseVisuelleVLM:
        model, processor = self._load_hf_vlm()
        image = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {
                        "type": "text",
                        "text": f"{_VLM_SYSTEM_PROMPT}\n\nQuestion du technicien : {question}",
                    },
                ],
            }
        ]
        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text_prompt],
            images=[image],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=512)
        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        data = _extract_json_block(output_text)
        data["backend_utilise"] = f"huggingface:{self.hf_model} ({self.device})"
        return AnalyseVisuelleVLM(**data)

    def analyze_image(self, image_path: str, question: str = "") -> AnalyseVisuelleVLM:
        """Analyse une photographie ou un schéma et retourne un résultat structuré Pydantic."""
        if not image_path or not os.path.exists(image_path):
            return AnalyseVisuelleVLM(
                ambiguite_detectee=True,
                raison_ambiguite="Fichier image introuvable.",
                questions_clarification=["Veuillez fournir une photographie valide de l'équipement."],
                confiance="faible",
                backend_utilise="none",
            )

        q = question.strip() or "Identifier le composant Yanmar 6LY3 et détecter toute anomalie."

        try:
            if self.backend == "hf_mps":
                return self._analyze_with_hf_mps(image_path, q)
            return self._analyze_with_ollama(image_path, q)
        except Exception as err:
            return AnalyseVisuelleVLM(
                composant_identifie="Analyse VLM indisponible",
                description_technique=(
                    f"Le VLM ({self.backend}: {self.ollama_model if self.backend == 'ollama' else self.hf_model}) "
                    f"n'a pas pu analyser l'image directement ({err}). "
                    "La recherche visuelle CLIP reste active sur les schémas du manuel."
                ),
                anomalies_visuelles=[],
                mots_cles_recherche=[],
                ambiguite_detectee=True,
                raison_ambiguite="Vérification visuelle par VLM non disponible ; confirmation humaine recommandée.",
                questions_clarification=[
                    "Pouvez-vous préciser le nom du sous-ensemble visible sur la photo (ex : pompe à huile, échangeur, injecteur) ?",
                    "Un code défaut (DTC) ou une mesure (pression/température) est-il affiché ?",
                ],
                confiance="faible",
                backend_utilise=f"fallback ({err.__class__.__name__})",
            )
