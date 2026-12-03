import os
import re
import math
from collections import Counter
import torch
import chromadb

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
    IMAGE_COLLECTION_NAME,
    TEXT_COLLECTION_NAME,
    TEXT_EMBED_MODEL,
)

DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
OLLAMA_BASE_URL = "http://localhost:11434"

GLOSSAIRE_FR_EN = {
    "vue exterieure": "external view",
    "vue extérieure": "external view",
    "pression d'huile": "lubricating oil pressure",
    "pression huile": "lubricating oil pressure",
    "huile": "lubricating oil",
    "liquide de refroidissement": "coolant cooling water",
    "refroidissement": "cooling water coolant",
    "thermostat": "thermostat valve opening",
    "ralenti": "idling speed",
    "regime moteur": "engine speed",
    "régime moteur": "engine speed",
    "couple de serrage": "tightening torque",
    "soupape": "valve clearance",
    "injecteur": "fuel injection",
    "turbocompresseur": "turbocharger boost",
    "batterie": "battery capacity",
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
"""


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

        chroma_dir = _resolve_chroma_path()
        self.chroma_client = chromadb.PersistentClient(path=chroma_dir)
        self.text_collection = self.chroma_client.get_collection(TEXT_COLLECTION_NAME)
        self.image_collection = self.chroma_client.get_collection(IMAGE_COLLECTION_NAME)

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

    def _get_llm(self, model_name: str | None = None) -> ChatOllama:
        return ChatOllama(
            model=model_name or self.model_name,
            temperature=0,
            base_url=OLLAMA_BASE_URL,
            num_ctx=4096,
            num_predict=750,
            keep_alive="15m",
        )

    def _build_english_search_query(self, user_question: str, incident_text: str = "") -> tuple[str, list[str]]:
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

        if not en_terms and user_question.strip():
            fast_llm = ChatOllama(
                model=self.model_name,
                temperature=0,
                base_url=OLLAMA_BASE_URL,
                num_ctx=1024,
                num_predict=35,
                keep_alive="15m",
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
    ) -> dict:
        retrieved_sources: dict[str, dict] = {}
        trace_actions = []

        incident_text = ""
        incident_block = ""
        if incident_txt_path and os.path.exists(incident_txt_path):
            incident_text = self._read_incident_report(incident_txt_path)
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

        visual_block = ""
        if query_image_path and os.path.exists(query_image_path):
            visual_matches = self._search_by_query_image(query_image_path, retrieved_sources)
            trace_actions.append(
                {
                    "step": 2,
                    "tool": "CLIP_Recherche_Visuelle",
                    "args": {"pages": [m["page"] for m in visual_matches]},
                }
            )
            lignes = [
                f"- Page {m['page']} (score CLIP {m['score']}) :\n{m['page_text_excerpt']}"
                for m in visual_matches
            ]
            visual_block = "\n\n--- PAGES VISUELLEMENT SIMILAIRES (CLIP) ---\n" + "\n\n".join(lignes)

        user_prompt = question.strip() or (
            "Analyse les éléments joints et donne les spécifications et schémas correspondants du manuel Yanmar 6LY3."
        )
        combined_query, exact_phrases = self._build_english_search_query(user_prompt, incident_text)
        hits = self.hybrid_retriever.retrieve(combined_query, exact_phrases, top_k=5)

        blocs = []
        for idx, hit in enumerate(hits):
            meta = hit.get("metadata") or {}
            page = str(meta.get("page_label", "?"))
            img_path = meta.get("image_path", "")
            if page != "?" and img_path and os.path.exists(img_path):
                retrieved_sources.setdefault(
                    page,
                    {
                        "path": img_path,
                        "reason": "Pertinence hybride (bge-m3 + BM25)",
                        "priority": idx + 1,
                    },
                )
            blocs.append(f"[Source Manuel - Page {page}]:\n{hit['text']}")

        trace_actions.append(
            {
                "step": 3,
                "tool": "Recherche_Hybride (bge-m3 + BM25)",
                "args": {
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
            f"{visual_block}"
            f"\n\n--- EXTRAITS DU MANUEL YANMAR 6LY3 ---\n"
            + "\n\n---\n\n".join(blocs)
        )

        return {
            "full_prompt": full_prompt,
            "images": sorted_images,
            "steps": trace_actions,
        }

    def diagnose(
        self,
        question: str = "",
        query_image_path: str | None = None,
        incident_txt_path: str | None = None,
        model_name: str | None = None,
    ) -> dict:
        """Exécute le diagnostic multimodal complet (synchronisé) pour le graphe LangGraph."""
        prep = self.prepare_context(
            question=question,
            query_image_path=query_image_path,
            incident_txt_path=incident_txt_path,
        )
        llm = self._get_llm(model_name)
        messages = [
            SystemMessage(content=PROMPT_SYSTEME),
            HumanMessage(content=prep["full_prompt"]),
        ]
        response = llm.invoke(messages)
        diagnostic_text = response.content if isinstance(response.content, str) else str(response.content)
        return {
            "diagnostic": diagnostic_text.strip(),
            "images": prep["images"],
            "steps": prep["steps"],
        }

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