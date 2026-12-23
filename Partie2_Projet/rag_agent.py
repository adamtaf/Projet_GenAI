import os
import re
import math
import time
from collections import Counter
from typing import Literal
import torch
import chromadb
from pydantic import BaseModel, Field

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from clip_embeddings import TransformersCLIPEmbedding, get_device
from ingest import (
    CHROMA_PATH,
    CLIP_EMBED_MODEL,
    FIGURE_COLLECTION_NAME,
    IMAGE_COLLECTION_NAME,
    TEXT_COLLECTION_NAME,
    TEXT_EMBED_MODEL,
)
from reranker import RerankerMode, YanmarCrossEncoderReranker
from vlm_analyzer import AnalyseVisuelleVLM, DEFAULT_VLM_OLLAMA_MODEL, VLMImageAnalyzer

DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
OLLAMA_BASE_URL = "http://localhost:11434"

GLOSSAIRE_FR_EN = {
    "vue exterieure": "external view",
    "vue extérieure": "external view",
    "pression d'huile": "lubricating oil pressure",
    "pression huile": "lubricating oil pressure",
    "pompe a huile": "lubricating oil pump",
    "pompe à huile": "lubricating oil pump",
    "filtre a huile": "oil filter",
    "filtre à huile": "oil filter",
    "huile": "lubricating oil",
    "liquide de refroidissement": "coolant cooling water",
    "refroidissement": "cooling water coolant",
    "echangeur": "heat exchanger cooler",
    "échangeur": "heat exchanger cooler",
    "surchauffe": "overheating coolant temperature high",
    "thermostat": "thermostat valve opening",
    "pompe eau de mer": "sea water pump impeller",
    "turbine": "impeller sea water pump",
    "ralenti": "idling speed",
    "regime moteur": "engine speed",
    "régime moteur": "engine speed",
    "couple de serrage": "tightening torque",
    "culasse": "cylinder head bolt torque",
    "soupape": "valve clearance",
    "injecteur": "fuel injection injector",
    "carburant": "fuel system filter injection",
    "turbocompresseur": "turbocharger boost pressure",
    "turbo": "turbocharger boost",
    "echappement": "exhaust manifold smoke",
    "échappement": "exhaust manifold smoke",
    "batterie": "battery capacity voltage",
    "alternateur": "alternator charging",
    "demarreur": "starting motor starter",
    "démarreur": "starting motor starter",
    "capteur": "sensor connector voltage",
    "compression": "compression pressure cylinder",
    "alarme": "alarm warning buzzer",
    "code defaut": "diagnostic trouble code DTC",
    "code défaut": "diagnostic trouble code DTC",
}

PROMPT_SYSTEME = """Tu es un ingénieur expert en maintenance navale spécialisé sur le moteur Yanmar 6LY3.

RÈGLES STRICTES :
1. Réponds EXCLUSIVEMENT EN FRANÇAIS technique précis et concis.
2. Appuie-toi UNIQUEMENT sur les extraits du manuel fournis ci-dessous. N'invente jamais de valeur ni de page.
3. Cite systématiquement les numéros de pages sources (ex: Page 21, Page 123). Si une page contient un schéma demandé, précise-le car son image est affichée sous ta réponse.
4. Si un rapport d'incident est joint, compare chaque mesure ou code DTC aux valeurs du manuel et liste les causes probables.
5. Différencie toujours les valeurs nominales de fonctionnement des seuils d'alarme / codes DTC.
6. En cas d'ambiguïté (photo floue, données manquantes), explicite tes incertitudes et formule des questions de clarification.
"""


class CitationSource(BaseModel):
    """Citation vérifiable extraite du manuel Yanmar 6LY3."""

    page: str = Field(description="Numéro de page du manuel (ex: '21').")
    document: str = Field(
        default="YANMAR-WORKSHOP-MANUAL-6LY3-ETP-STP-UTP.pdf",
        description="Nom du document source.",
    )
    extrait_pertinent: str = Field(description="Court extrait ou valeur clé issue de cette page.")


class DiagnosticMultimodalResponse(BaseModel):
    """Sortie structurée Pydantic (Étape 2 — L2.2 & L2.6)."""

    reponse_technique: str = Field(
        description="Réponse technique complète en français, sourcée avec les numéros de page."
    )
    citations: list[CitationSource] = Field(
        default_factory=list,
        description="Liste des citations vérifiables issues du manuel.",
    )
    niveau_confiance: Literal["eleve", "moyen", "faible"] = Field(
        default="moyen",
        description="Niveau de confiance global du diagnostic.",
    )
    incertitudes: list[str] = Field(
        default_factory=list,
        description="Points d'incertitude ou mesures manquantes.",
    )
    necessite_clarification: bool = Field(
        default=False,
        description="True si une clarification du technicien est nécessaire avant action.",
    )
    questions_clarification: list[str] = Field(
        default_factory=list,
        description="Questions précises à poser au technicien en cas d'ambiguïté.",
    )


def _resolve_chroma_path() -> str:
    """Résout le chemin vers chroma_db (local ou dans ../partie_1)."""
    if os.path.exists(CHROMA_PATH):
        return CHROMA_PATH
    alt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chroma_db"))
    if os.path.exists(alt_path):
        return alt_path
    return CHROMA_PATH


class FastHybridRetriever:
    """Recherche hybride rapide : 1 vecteur bge-m3 + scoring lexical BM25 en mémoire."""

    def __init__(self, text_index: VectorStoreIndex, text_collection):
        self.vector_retriever = text_index.as_retriever(similarity_top_k=8)
        raw = text_collection.get(include=["documents", "metadatas"])
        self.ids = raw.get("ids") or []
        self.documents = raw.get("documents") or []
        self.metadatas = raw.get("metadatas") or []

        self.tokenized_docs = [self._tokenize(doc) for doc in self.documents]
        self.doc_freqs = Counter()
        for tokens in self.tokenized_docs:
            for token in set(tokens):
                self.doc_freqs[token] += 1

        self.num_docs = len(self.documents)
        self.avg_doc_len = (
            sum(len(t) for t in self.tokenized_docs) / self.num_docs if self.num_docs else 1.0
        )

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", (text or "").lower())

    def _bm25_search(self, query: str, exact_phrases: list[str], top_k: int = 8) -> list[dict]:
        query_tokens = self._tokenize(query)
        if not query_tokens or self.num_docs == 0:
            return []

        k1, b = 1.5, 0.75
        scored = []

        for idx, doc_tokens in enumerate(self.tokenized_docs):
            if not doc_tokens:
                continue
            tf = Counter(doc_tokens)
            doc_len = len(doc_tokens)
            score = 0.0

            for qt in query_tokens:
                df = self.doc_freqs.get(qt, 0)
                if df == 0:
                    continue
                idf = math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)
                freq = tf.get(qt, 0)
                denom = freq + k1 * (1.0 - b + b * (doc_len / self.avg_doc_len))
                score += idf * (freq * (k1 + 1.0)) / denom

            doc_lower = self.documents[idx].lower()
            for phrase in exact_phrases:
                if len(phrase) >= 4 and phrase in doc_lower:
                    score += 8.0

            if score > 0:
                scored.append((score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "id": self.ids[idx],
                "text": self.documents[idx],
                "metadata": self.metadatas[idx] or {},
            }
            for _, idx in scored[:top_k]
        ]

    def retrieve(self, combined_query: str, exact_phrases: list[str], top_k: int = 5) -> list[dict]:
        rrf_scores: dict[str, float] = {}
        chunks_by_id: dict[str, dict] = {}
        k_rrf = 60.0

        for rank, item in enumerate(self.vector_retriever.retrieve(combined_query)):
            node = item.node
            cid = node.node_id
            chunks_by_id[cid] = {
                "id": cid,
                "text": node.text,
                "metadata": node.metadata or {},
            }
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k_rrf + rank + 1)

        for rank, hit in enumerate(self._bm25_search(combined_query, exact_phrases, top_k=8)):
            cid = hit["id"]
            chunks_by_id[cid] = hit
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.3 / (k_rrf + rank + 1)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        return [chunks_by_id[cid] for cid in ranked_ids[:top_k]]


class YanmarMultimodalAgent:
    def __init__(self, model_name: str = DEFAULT_OLLAMA_MODEL):
        self.device = get_device()
        self.model_name = model_name

        model_kwargs = {"torch_dtype": torch.float16} if self.device in ("mps", "cuda") else {}
        self.text_embed_model = HuggingFaceEmbedding(
            model_name=TEXT_EMBED_MODEL,
            device=self.device,
            model_kwargs=model_kwargs,
        )

        self._clip_embed_model: TransformersCLIPEmbedding | None = None
        self._rerankers: dict[str, YanmarCrossEncoderReranker] = {}
        self._vlm_analyzers: dict[tuple[str, str], VLMImageAnalyzer] = {}

        chroma_dir = _resolve_chroma_path()
        self.chroma_client = chromadb.PersistentClient(path=chroma_dir)
        self.text_collection = self.chroma_client.get_collection(TEXT_COLLECTION_NAME)
        self.image_collection = self.chroma_client.get_collection(IMAGE_COLLECTION_NAME)
        try:
            self.figure_collection = self.chroma_client.get_collection(FIGURE_COLLECTION_NAME)
        except Exception:
            self.figure_collection = None

        text_vector_store = ChromaVectorStore(chroma_collection=self.text_collection)
        self.text_index = VectorStoreIndex.from_vector_store(
            vector_store=text_vector_store,
            embed_model=self.text_embed_model,
        )
        self.hybrid_retriever = FastHybridRetriever(self.text_index, self.text_collection)

    def _get_clip_model(self) -> TransformersCLIPEmbedding:
        if self._clip_embed_model is None:
            self._clip_embed_model = TransformersCLIPEmbedding(model_name=CLIP_EMBED_MODEL)
        return self._clip_embed_model

    def _get_reranker(self, mode: RerankerMode = "adapted") -> YanmarCrossEncoderReranker:
        if mode not in self._rerankers:
            self._rerankers[mode] = YanmarCrossEncoderReranker(mode=mode)
        return self._rerankers[mode]

    def _get_vlm_analyzer(
        self,
        backend: str = "ollama",
        vlm_model: str = DEFAULT_VLM_OLLAMA_MODEL,
    ) -> VLMImageAnalyzer:
        key = (backend, vlm_model)
        if key not in self._vlm_analyzers:
            if backend == "hf_mps":
                self._vlm_analyzers[key] = VLMImageAnalyzer(backend="hf_mps", hf_model=vlm_model)
            else:
                self._vlm_analyzers[key] = VLMImageAnalyzer(backend="ollama", ollama_model=vlm_model)
        return self._vlm_analyzers[key]

    def _get_llm(self, model_name: str | None = None) -> ChatOllama:
        return ChatOllama(
            model=model_name or self.model_name,
            temperature=0,
            base_url=OLLAMA_BASE_URL,
            num_ctx=3072,
            num_predict=512,
            keep_alive="30m",
        )

    def _build_english_search_query(
        self,
        user_question: str,
        incident_text: str = "",
        use_llm_query_expansion: bool = False,
    ) -> tuple[str, list[str]]:
        q_lower = user_question.lower()
        en_terms = []
        exact_phrases = []

        for fr_key, en_val in GLOSSAIRE_FR_EN.items():
            if fr_key in q_lower:
                en_terms.append(en_val)
                exact_phrases.append(en_val.lower())

        dtc_codes = re.findall(r"\bP\d{4}\b", f"{user_question} {incident_text}".upper())
        for code in dict.fromkeys(dtc_codes):
            en_terms.append(f"DTC {code}")
            exact_phrases.append(code.lower())

        if use_llm_query_expansion and not en_terms and user_question.strip():
            fast_llm = ChatOllama(
                model=self.model_name,
                temperature=0,
                base_url=OLLAMA_BASE_URL,
                num_ctx=1024,
                num_predict=30,
                keep_alive="30m",
            )
            prompt = (
                "Translate these engine maintenance keywords into 3-6 English technical keywords "
                "(no sentence, only keywords):\n"
                f"{user_question[:300]}"
            )
            try:
                translated = fast_llm.invoke([HumanMessage(content=prompt)]).content.strip()
                if translated:
                    en_terms.append(translated)
                    exact_phrases.append(translated.lower())
            except Exception:
                pass

        combined = " ".join(en_terms + [user_question]).strip()
        return combined, exact_phrases

    def _search_by_query_image(self, image_path: str, retrieved_sources: dict) -> list[dict]:
        clip_model = self._get_clip_model()
        query_vec = clip_model.get_image_embedding(image_path)
        res = self.image_collection.query(
            query_embeddings=[query_vec],
            n_results=3,
            include=["metadatas", "distances"],
        )

        visual_matches = []
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        for rank, (meta, dist) in enumerate(zip(metas, dists)):
            meta = meta or {}
            page = str(meta.get("page_label", "?"))
            img_path = meta.get("image_path", "")
            score = round(1.0 - float(dist), 4)

            if page != "?" and img_path and os.path.exists(img_path):
                retrieved_sources[page] = {
                    "path": img_path,
                    "reason": f"Correspondance visuelle CLIP (score: {score})",
                    "priority": rank,
                }

            txt_res = self.text_collection.get(where={"page_label": page})
            page_text = "\n".join(txt_res.get("documents") or [])[:1200]
            visual_matches.append(
                {
                    "page": page,
                    "path": img_path,
                    "score": score,
                    "page_text_excerpt": page_text,
                }
            )
        return visual_matches

    def _search_images_by_text(
        self, query_text: str, retrieved_sources: dict, top_k: int = 2
    ) -> list[dict]:
        """Recherche texte -> image via encodeur multilingue compatible CLIP (Étape 2 — L2.2)."""
        if not query_text.strip():
            return []
        clip_model = self._get_clip_model()
        text_vec = clip_model.get_text_embedding(query_text)

        matches: list[dict] = []
        collections = [("pages", self.image_collection)]
        if self.figure_collection is not None:
            collections.append(("figures", self.figure_collection))

        for source_kind, col in collections:
            res = col.query(
                query_embeddings=[text_vec],
                n_results=top_k,
                include=["metadatas", "distances"],
            )
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            for rank, (meta, dist) in enumerate(zip(metas, dists)):
                meta = meta or {}
                page = str(meta.get("page_label", "?"))
                img_path = meta.get("image_path", "")
                score = round(1.0 - float(dist), 4)
                if page != "?" and img_path and os.path.exists(img_path):
                    retrieved_sources.setdefault(
                        page,
                        {
                            "path": img_path,
                            "reason": f"Recherche texte-image CLIP ({source_kind}, score: {score})",
                            "priority": 3 + rank,
                        },
                    )
                matches.append(
                    {
                        "page": page,
                        "path": img_path,
                        "score": score,
                        "source_kind": source_kind,
                    }
                )
        return matches

    def _read_incident_report(self, txt_path: str) -> str:
        docs = SimpleDirectoryReader(input_files=[txt_path]).load_data()
        full_text = "\n\n".join(d.text for d in docs if d.text).strip()
        if len(full_text) <= 6000:
            return full_text

        splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
        idx = VectorStoreIndex.from_documents(
            docs,
            embed_model=self.text_embed_model,
            transformations=[splitter],
        )
        nodes = idx.as_retriever(similarity_top_k=4).retrieve("DTC fault alarm pressure temperature")
        return "\n\n".join(n.node.text for n in nodes)

    def prepare_context(
        self,
        question: str = "",
        query_image_path: str | None = None,
        incident_txt_path: str | None = None,
        reranker_mode: RerankerMode = "adapted",
        vlm_backend: str = "ollama",
        vlm_model: str = DEFAULT_VLM_OLLAMA_MODEL,
        use_clip_text_search: bool = True,
    ) -> dict:
        t_start = time.perf_counter()
        retrieved_sources: dict[str, dict] = {}
        trace_actions = []
        timings: dict[str, float] = {}

        incident_text = ""
        incident_block = ""
        if incident_txt_path and os.path.exists(incident_txt_path):
            t0 = time.perf_counter()
            incident_text = self._read_incident_report(incident_txt_path)
            timings["incident_txt"] = round(time.perf_counter() - t0, 2)
            incident_block = (
                f"\n\n--- RAPPORT D'INCIDENT JOINT ({os.path.basename(incident_txt_path)}) ---\n"
                f"{incident_text}"
            )
            trace_actions.append(
                {
                    "step": 1,
                    "tool": "Lecture_Rapport_Incident",
                    "args": {"fichier": os.path.basename(incident_txt_path)},
                }
            )

        vlm_analysis: AnalyseVisuelleVLM | None = None
        vlm_block = ""
        visual_block = ""
        if query_image_path and os.path.exists(query_image_path):
            # 2a. Analyse VLM (Qwen2.5-VL) — L2.1
            t0 = time.perf_counter()
            vlm_analyzer = self._get_vlm_analyzer(backend=vlm_backend, vlm_model=vlm_model)
            vlm_analysis = vlm_analyzer.analyze_image(query_image_path, question)
            timings["vlm"] = round(time.perf_counter() - t0, 2)
            trace_actions.append(
                {
                    "step": len(trace_actions) + 1,
                    "tool": "VLM_Analyse_Image",
                    "args": {
                        "composant": vlm_analysis.composant_identifie,
                        "confiance": vlm_analysis.confiance,
                        "ambiguite": vlm_analysis.ambiguite_detectee,
                        "backend": vlm_analysis.backend_utilise,
                    },
                }
            )
            vlm_block = (
                "\n\n--- ANALYSE VISUELLE PAR VLM (Qwen2.5-VL) ---\n"
                f"Composant identifié : {vlm_analysis.composant_identifie} (confiance: {vlm_analysis.confiance})\n"
                f"Description : {vlm_analysis.description_technique}\n"
                f"Anomalies visuelles : {', '.join(vlm_analysis.anomalies_visuelles) or 'Aucune détectée'}\n"
                f"Ambiguïté détectée : {vlm_analysis.ambiguite_detectee} "
                f"({vlm_analysis.raison_ambiguite or 'RAS'})"
            )

            # 2b. Recherche visuelle image -> image CLIP
            t0 = time.perf_counter()
            visual_matches = self._search_by_query_image(query_image_path, retrieved_sources)
            timings["clip_img"] = round(time.perf_counter() - t0, 2)
            trace_actions.append(
                {
                    "step": len(trace_actions) + 1,
                    "tool": "CLIP_Recherche_Visuelle",
                    "args": {"pages": [m["page"] for m in visual_matches]},
                }
            )
            lignes = [
                f"- Page {m['page']} (score CLIP {m['score']}) :\n{m['page_text_excerpt'][:700]}"
                for m in visual_matches
            ]
            visual_block = "\n\n--- PAGES VISUELLEMENT SIMILAIRES (CLIP) ---\n" + "\n\n".join(lignes)

        user_prompt = question.strip() or (
            "Analyse les éléments joints et donne les spécifications et schémas correspondants du manuel Yanmar 6LY3."
        )
        vlm_keywords = " ".join(vlm_analysis.mots_cles_recherche) if vlm_analysis else ""
        enriched_question = f"{user_prompt} {vlm_keywords}".strip()

        # 3. Recherche texte -> image multilingue CLIP (optionnelle / rapide si en cache)
        if use_clip_text_search:
            t0 = time.perf_counter()
            text_img_matches = self._search_images_by_text(enriched_question, retrieved_sources, top_k=2)
            timings["clip_text"] = round(time.perf_counter() - t0, 2)
            if text_img_matches:
                trace_actions.append(
                    {
                        "step": len(trace_actions) + 1,
                        "tool": "CLIP_Recherche_Texte_Image",
                        "args": {
                            "backend": self._get_clip_model().active_text_backend,
                            "pages": [m["page"] for m in text_img_matches],
                        },
                    }
                )

        # 4. Recherche hybride (bge-m3 + BM25) puis Reranking Cross-Encoder (L2.2 & L2.4)
        t0 = time.perf_counter()
        combined_query, exact_phrases = self._build_english_search_query(
            enriched_question, incident_text, use_llm_query_expansion=False
        )
        candidates = self.hybrid_retriever.retrieve(combined_query, exact_phrases, top_k=12)
        timings["hybrid_search"] = round(time.perf_counter() - t0, 2)

        t0 = time.perf_counter()
        reranker = self._get_reranker(mode=reranker_mode)
        hits = reranker.rerank(combined_query, candidates, top_k=5)
        timings["rerank"] = round(time.perf_counter() - t0, 2)

        blocs = []
        for idx, hit in enumerate(hits):
            meta = hit.get("metadata") or {}
            page = str(meta.get("page_label", "?"))
            img_path = meta.get("image_path", "")
            score_info = f" | score rerank: {hit['rerank_score']}" if "rerank_score" in hit else ""
            if page != "?" and img_path and os.path.exists(img_path):
                retrieved_sources.setdefault(
                    page,
                    {
                        "path": img_path,
                        "reason": f"Pertinence multimodale ({reranker.model_label}{score_info})",
                        "priority": idx + 1,
                    },
                )
            blocs.append(f"[Source Manuel - Page {page}]:\n{hit['text'][:950]}")

        trace_actions.append(
            {
                "step": len(trace_actions) + 1,
                "tool": f"Reranking_Multimodal ({reranker.active_mode})",
                "args": {
                    "reranker": reranker.model_label,
                    "mots_cles": exact_phrases or [combined_query[:60]],
                    "pages_trouvees": [
                        str((h.get("metadata") or {}).get("page_label", "?")) for h in hits
                    ],
                },
            }
        )

        sorted_images = [
            {"page": page, "path": info["path"], "reason": info["reason"]}
            for page, info in sorted(
                retrieved_sources.items(),
                key=lambda item: item[1].get("priority", 99),
            )
        ]

        full_prompt = (
            f"QUESTION : {user_prompt}"
            f"{incident_block}"
            f"{vlm_block}"
            f"{visual_block}"
            f"\n\n--- EXTRAITS DU MANUEL YANMAR 6LY3 ---\n"
            + "\n\n---\n\n".join(blocs)
        )

        timings["retrieval_total"] = round(time.perf_counter() - t_start, 2)
        return {
            "full_prompt": full_prompt,
            "images": sorted_images,
            "steps": trace_actions,
            "vlm_analysis": vlm_analysis.model_dump() if vlm_analysis else None,
            "hits": hits,
            "timings": timings,
            "reranker_label": reranker.model_label,
        }

    @staticmethod
    def build_structured_result(prep: dict, answer_text: str) -> dict:
        """
        Construit la sortie structurée Pydantic `DiagnosticMultimodalResponse`
        en une seule passe LLM (citations vérifiables issues directement des chunks).
        """
        hits = prep.get("hits") or []
        vlm_data = prep.get("vlm_analysis") or {}

        citations = [
            CitationSource(
                page=str((h.get("metadata") or {}).get("page_label", "?")),
                extrait_pertinent=re.sub(r"\s+", " ", (h.get("text") or "").strip())[:180],
            )
            for h in hits[:4]
        ]

        # Estimation réaliste de la confiance à partir du reranker + ambiguïté VLM
        top_score = hits[0].get("rerank_score") if hits else None
        incertitudes: list[str] = []
        questions_clarification: list[str] = []
        necessite_clarification = False

        if vlm_data.get("ambiguite_detectee"):
            necessite_clarification = True
            if vlm_data.get("raison_ambiguite"):
                incertitudes.append(vlm_data["raison_ambiguite"])
            questions_clarification.extend(vlm_data.get("questions_clarification", []))

        if not hits:
            confiance: Literal["eleve", "moyen", "faible"] = "faible"
            necessite_clarification = True
            incertitudes.append("Aucun passage pertinent trouvé dans le manuel Yanmar 6LY3.")
            questions_clarification.append(
                "Pouvez-vous préciser le composant exact, le régime moteur ou le code défaut (DTC) ?"
            )
        elif vlm_data.get("ambiguite_detectee"):
            confiance = "faible"
        elif top_score is not None and top_score >= 1.5:
            confiance = "eleve"
        elif top_score is not None and top_score < -1.0:
            confiance = "faible"
            incertitudes.append("Score de pertinence du reranker faible : vérifier manuellement les pages citées.")
        else:
            confiance = "moyen"

        structured_obj = DiagnosticMultimodalResponse(
            reponse_technique=answer_text.strip(),
            citations=citations,
            niveau_confiance=confiance,
            incertitudes=incertitudes,
            necessite_clarification=necessite_clarification,
            questions_clarification=list(dict.fromkeys(questions_clarification)),
        )
        return {
            "diagnostic": structured_obj.reponse_technique,
            "structured_output": structured_obj.model_dump(),
            "vlm_analysis": prep.get("vlm_analysis"),
            "images": prep["images"],
            "steps": prep["steps"],
            "timings": prep.get("timings", {}),
        }

    def diagnose(
        self,
        question: str = "",
        query_image_path: str | None = None,
        incident_txt_path: str | None = None,
        model_name: str | None = None,
        reranker_mode: RerankerMode = "adapted",
        vlm_backend: str = "ollama",
        vlm_model: str = DEFAULT_VLM_OLLAMA_MODEL,
        use_clip_text_search: bool = True,
    ) -> dict:
        """Exécute le diagnostic multimodal complet en UNE seule passe LLM (L2.2 & L2.6)."""
        prep = self.prepare_context(
            question=question,
            query_image_path=query_image_path,
            incident_txt_path=incident_txt_path,
            reranker_mode=reranker_mode,
            vlm_backend=vlm_backend,
            vlm_model=vlm_model,
            use_clip_text_search=use_clip_text_search,
        )
        t0 = time.perf_counter()
        llm = self._get_llm(model_name)
        messages = [
            SystemMessage(content=PROMPT_SYSTEME),
            HumanMessage(content=prep["full_prompt"]),
        ]
        response = llm.invoke(messages)
        raw_text = response.content if isinstance(response.content, str) else str(response.content)
        prep["timings"]["llm_generation"] = round(time.perf_counter() - t0, 2)
        return self.build_structured_result(prep, raw_text)

    def stream_answer(
        self,
        full_prompt: str,
        chat_history: list[dict] | None = None,
        model_name: str | None = None,
    ):
        """Génère la réponse token par token en streaming."""
        llm = self._get_llm(model_name)
        messages = [SystemMessage(content=PROMPT_SYSTEME)]

        if chat_history:
            for msg in chat_history[-4:]:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

        messages.append(HumanMessage(content=full_prompt))

        for chunk in llm.stream(messages):
            if chunk.content:
                yield chunk.content