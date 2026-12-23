"""
Workflow LangGraph d'orchestration agentique et MCP — Livrables L3.1, L3.3, L3.4, L3.5.

Architecture du graphe d'états :
  [START]
     │
     ▼
  1. diagnostic_rag       ──► Interroge le moteur RAG Multimodal (Partie 1 : bge-m3 + BM25 + CLIP)
     │
     ▼
  2. consultation_gmao    ──► Appelle via MCP : get_equipment_history() et get_open_tickets()
     │
     ▼
  3. redaction_brouillon  ──► Génère un brouillon structuré (title, description) et vérifie les doublons
     │
     ▼
  4. validation_humaine   ──► ⏸️ INTERRUPT() : suspend le graphe pour approbation humaine explicite
     │
     ├── (Si rejeté) ───────► 5b. annulation ────► [END]
     │
     └── (Si approuvé) ─────► 5a. creation_ticket ► Appelle via MCP : create_ticket(..., approval_token)
                                                         │
                                                         ▼
                                                       [END]
"""

import asyncio
import hashlib
import hmac
import json
import os
import time
from typing import Literal, TypedDict

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from rag_agent import DEFAULT_OLLAMA_MODEL, OLLAMA_BASE_URL, YanmarMultimodalAgent

MCP_SERVER_URL = os.environ.get("MAINTENANCE_MCP_URL", "http://127.0.0.1:8000/mcp")
APPROVAL_SECRET = os.environ.get("SAV_APPROVAL_SECRET", "yanmar-sav-secret-2026")


# =====================================================================
# 1. SCHÉMAS DE DONNÉES ET ÉTAT PARTAGÉ DU GRAPHE (L3.1 & L3.4)
# =====================================================================

class BrouillonTicket(BaseModel):
    """Schéma structuré imposé au LLM pour préparer un brouillon de ticket GMAO."""

    title: str = Field(
        description="Titre court et technique du ticket incluant le code équipement et le symptôme."
    )
    description: str = Field(
        description=(
            "Description structurée comprenant : 1) Constat et mesures, "
            "2) Références du manuel Yanmar 6LY3, 3) Actions de maintenance recommandées."
        )
    )
    doublon_potentiel: bool = Field(
        description="True si un ticket ouvert sur cet équipement couvre déjà exactement ce problème."
    )
    justification_doublon: str = Field(
        description="Explication courte si doublon_potentiel est True, sinon 'Aucun ticket ouvert similaire'."
    )


class MaintenanceState(TypedDict, total=False):
    # Entrées initiales
    question: str
    equipment_id: str
    user_id: str
    model_name: str
    query_image_path: str | None
    incident_txt_path: str | None
    reranker_mode: Literal["none", "initial", "adapted"]
    vlm_backend: str
    vlm_model: str
    use_clip_text_search: bool
    generate_ticket_draft: bool
    precomputed_rag: dict | None

    # Sorties de l'étape 1 (RAG Multimodal + VLM + Reranker)
    diagnostic_rag: str
    structured_diagnostic: dict | None
    vlm_analysis: dict | None
    manual_images: list[dict]
    rag_steps: list[dict]
    step_timings: dict[str, float]

    # Sorties de l'étape 2 (Consultations MCP en lecture)
    equipment_history: list[dict]
    open_tickets: list[dict]

    # Sorties de l'étape 3 (Brouillon généré)
    draft_title: str
    draft_description: str
    doublon_potentiel: bool
    justification_doublon: str

    # Décision humaine (Étape 4 - HITL)
    human_approved: bool
    approved_title: str
    approved_description: str
    approval_token: str

    # Sortie finale (Étape 5 - Écriture MCP ou Annulation)
    ticket_result: dict
    workflow_status: Literal[
        "en_cours",
        "diagnostic_seulement",
        "en_attente_validation",
        "ticket_cree",
        "rejete_par_humain",
        "erreur_securite_mcp",
    ]
    trace_execution: list[str]


# =====================================================================
# 2. UTILITAIRES MCP ET SIGNATURE CRYPTOGRAPHIQUE (L3.3 & L3.5)
# =====================================================================

def generer_jeton_approbation(
    user_id: str, equipment_id: str, title: str, description: str
) -> str:
    """
    Génère un jeton d'approbation humaine lié cryptographiquement (HMAC-SHA256)
    à l'utilisateur et au contenu exact validé.
    """
    canonical = (
        f"{user_id.strip()}|"
        f"{equipment_id.strip().upper()}|"
        f"{title.strip()}|"
        f"{description.strip()}"
    )
    signature = hmac.new(
        APPROVAL_SECRET.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{user_id.strip()}:{signature}"


def _parse_mcp_tool_output(raw_output) -> dict:
    """Normalise la réponse retournée par un outil langchain-mcp-adapters."""
    if isinstance(raw_output, dict):
        return raw_output
    if isinstance(raw_output, list):
        texts = [
            item.get("text", "")
            for item in raw_output
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        raw_output = "\n".join(texts)
    if isinstance(raw_output, str):
        return json.loads(raw_output)
    raise ValueError(f"Format de réponse MCP inattendu : {type(raw_output)}")


def _make_mcp_client() -> MultiServerMCPClient:
    return MultiServerMCPClient(
        {"maintenance": {"transport": "streamable_http", "url": MCP_SERVER_URL}}
    )


async def _call_mcp_batch(calls: list[tuple[str, dict]]) -> list[dict]:
    """Exécute un ou plusieurs appels d'outils MCP dans UNE seule session HTTP."""
    client = _make_mcp_client()
    async with client.session("maintenance") as session:
        tools = await load_mcp_tools(session)
        tools_map = {t.name: t for t in tools}

        missing = [name for name, _ in calls if name not in tools_map]
        if missing:
            raise LookupError(
                f"Outils MCP introuvables : {missing}. Disponibles : {list(tools_map.keys())}"
            )

        raw_results = await asyncio.gather(
            *(tools_map[name].ainvoke(args) for name, args in calls)
        )
        return [_parse_mcp_tool_output(r) for r in raw_results]


async def _get_mcp_tools_map() -> dict:
    """Compatibilité : retourne les outils MCP indexés par nom."""
    client = _make_mcp_client()
    tools = await client.get_tools()
    return {t.name: t for t in tools}


# =====================================================================
# 3. DÉFINITION DES NŒUDS DU GRAPHE LANGGRAPH (L3.1)
# =====================================================================

def creer_workflow_maintenance(rag_engine: YanmarMultimodalAgent):
    """Construit et compile le graphe LangGraph avec persistance mémoire (MemorySaver)."""

    def noeud_diagnostic_rag(state: MaintenanceState) -> dict:
        """Nœud 1 : Exécute (ou réutilise si pré-streamé) le diagnostic multimodal."""
        t0 = time.perf_counter()
        trace = list(state.get("trace_execution") or [])
        timings = dict(state.get("step_timings") or {})
        reranker_mode = state.get("reranker_mode", "adapted")

        precomputed = state.get("precomputed_rag")
        if precomputed:
            res = precomputed
            elapsed = timings.get("diagnostic_rag", round(time.perf_counter() - t0, 2))
            trace.append(
                f"[1/5] Diagnostic RAG multimodal streamé (reranker={reranker_mode}, {elapsed:.1f}s)."
            )
        else:
            res = rag_engine.diagnose(
                question=state.get("question", ""),
                query_image_path=state.get("query_image_path"),
                incident_txt_path=state.get("incident_txt_path"),
                model_name=state.get("model_name", DEFAULT_OLLAMA_MODEL),
                reranker_mode=reranker_mode,
                vlm_backend=state.get("vlm_backend", "ollama"),
                vlm_model=state.get("vlm_model", "qwen2.5vl:7b"),
                use_clip_text_search=state.get("use_clip_text_search", True),
            )
            elapsed = round(time.perf_counter() - t0, 2)
            trace.append(
                f"[1/5] Diagnostic RAG multimodal effectué (reranker={reranker_mode}, {elapsed:.1f}s)."
            )

        timings["diagnostic_rag"] = elapsed
        return {
            "diagnostic_rag": res["diagnostic"],
            "structured_diagnostic": res.get("structured_output"),
            "vlm_analysis": res.get("vlm_analysis"),
            "manual_images": res["images"],
            "rag_steps": res["steps"],
            "workflow_status": "en_cours",
            "trace_execution": trace,
            "step_timings": timings,
        }

    async def noeud_consultation_gmao(state: MaintenanceState) -> dict:
        """Nœud 2 : Consulte l'historique et les tickets ouverts via UNE seule session MCP."""
        t0 = time.perf_counter()
        trace = list(state.get("trace_execution") or [])
        timings = dict(state.get("step_timings") or {})
        eq_id = state.get("equipment_id", "YANMAR-6LY3-01").strip().upper()

        hist_data, tickets_data = await _call_mcp_batch(
            [
                ("get_equipment_history", {"equipment_id": eq_id}),
                ("get_open_tickets", {"equipment_id": eq_id}),
            ]
        )

        history_list = hist_data.get("history", [])
        open_tickets_list = tickets_data.get("open_tickets", [])
        elapsed = round(time.perf_counter() - t0, 2)
        timings["consultation_gmao"] = elapsed

        trace.append(
            f"[2/5] Consultation MCP GMAO ({eq_id}) : "
            f"{len(history_list)} intervention(s), {len(open_tickets_list)} ticket(s) ouvert(s) ({elapsed:.2f}s)."
        )
        return {
            "equipment_history": history_list,
            "open_tickets": open_tickets_list,
            "trace_execution": trace,
            "step_timings": timings,
        }

    def _build_fallback_draft(state: MaintenanceState, eq_id: str) -> BrouillonTicket:
        q = (state.get("question") or "Anomalie signalée").strip()
        short_q = (q[:70] + "...") if len(q) > 70 else q
        open_tickets = state.get("open_tickets") or []
        q_words = set(q.lower().split())
        doublon = False
        justif = "Aucun ticket ouvert similaire."
        for tk in open_tickets:
            tk_words = set((tk.get("title", "") + " " + tk.get("description", "")).lower().split())
            if len(q_words & tk_words) >= 3:
                doublon = True
                justif = f"Recoupement possible avec le ticket ouvert {tk.get('ticket_id')} : {tk.get('title')}."
                break
        diag_excerpt = (state.get("diagnostic_rag") or "")[:900]
        return BrouillonTicket(
            title=f"[{eq_id}] {short_q}",
            description=f"Constat : {q}\n\nSynthèse diagnostic :\n{diag_excerpt}",
            doublon_potentiel=doublon,
            justification_doublon=justif,
        )

    def noeud_redaction_brouillon(state: MaintenanceState) -> dict:
        """Nœud 3 : Génère rapidement un brouillon structuré de ticket GMAO."""
        t0 = time.perf_counter()
        trace = list(state.get("trace_execution") or [])
        timings = dict(state.get("step_timings") or {})
        eq_id = state.get("equipment_id", "YANMAR-6LY3-01").strip().upper()

        if not state.get("generate_ticket_draft", True):
            timings["redaction_brouillon"] = 0.0
            trace.append("[3/5] Mode diagnostic rapide : génération de ticket ignorée.")
            return {
                "workflow_status": "diagnostic_seulement",
                "trace_execution": trace,
                "step_timings": timings,
            }

        llm = ChatOllama(
            model=state.get("model_name", DEFAULT_OLLAMA_MODEL),
            base_url=OLLAMA_BASE_URL,
            temperature=0,
            num_ctx=2048,
            num_predict=320,
            keep_alive="30m",
        )

        # Prompt compact pour réduire le temps de génération LLM
        open_tickets = state.get("open_tickets", [])
        history = state.get("equipment_history", [])[-3:]
        prompt = (
            f"Équipement : {eq_id}\n"
            f"Symptôme : {state.get('question', '')}\n"
            f"Diagnostic (résumé) :\n{(state.get('diagnostic_rag', '') or '')[:1200]}\n\n"
            f"Historique récent : {json.dumps(history, ensure_ascii=False)}\n"
            f"Tickets ouverts : {json.dumps(open_tickets, ensure_ascii=False)}\n\n"
            f"Rédige un brouillon de ticket en français. "
            f"Le titre doit commencer par [{eq_id}]. "
            f"Indique doublon_potentiel=true si un ticket ouvert traite déjà du même problème."
        )

        try:
            structured_llm = llm.with_structured_output(BrouillonTicket)
            brouillon: BrouillonTicket = structured_llm.invoke(
                [
                    SystemMessage(content="Tu génères uniquement des brouillons GMAO concis en français."),
                    HumanMessage(content=prompt),
                ]
            )
        except Exception:
            brouillon = _build_fallback_draft(state, eq_id)

        elapsed = round(time.perf_counter() - t0, 2)
        timings["redaction_brouillon"] = elapsed
        trace.append(
            f"[3/5] Brouillon de ticket prêt ({elapsed:.1f}s). En attente d'approbation humaine."
        )
        return {
            "draft_title": brouillon.title,
            "draft_description": brouillon.description,
            "doublon_potentiel": brouillon.doublon_potentiel,
            "justification_doublon": brouillon.justification_doublon,
            "workflow_status": "en_attente_validation",
            "trace_execution": trace,
            "step_timings": timings,
        }

    def noeud_validation_humaine(state: MaintenanceState) -> dict:
        """
        Nœud 4 : Interrompt le graphe (Human-in-the-Loop) pour soumettre le brouillon à l'humain.
        À la reprise via Command(resume=...), récupère la décision et le jeton signé.
        """
        decision_humaine = interrupt(
            {
                "message": "Approbation humaine requise avant création du ticket dans la GMAO.",
                "equipment_id": state.get("equipment_id"),
                "user_id": state.get("user_id"),
                "draft_title": state.get("draft_title"),
                "draft_description": state.get("draft_description"),
                "doublon_potentiel": state.get("doublon_potentiel", False),
            }
        )

        trace = list(state.get("trace_execution") or [])
        approved = bool(decision_humaine.get("approved", False))

        if not approved:
            trace.append("[4/5] Brouillon rejeté par l'opérateur humain. Aucune écriture MCP.")
            return {
                "human_approved": False,
                "workflow_status": "rejete_par_humain",
                "trace_execution": trace,
            }

        approved_title = decision_humaine.get("title", state.get("draft_title", ""))
        approved_description = decision_humaine.get(
            "description", state.get("draft_description", "")
        )
        approval_token = decision_humaine.get("approval_token", "")

        trace.append(
            f"[4/5] Brouillon approuvé et signé par '{state.get('user_id')}'."
        )
        return {
            "human_approved": True,
            "approved_title": approved_title,
            "approved_description": approved_description,
            "approval_token": approval_token,
            "trace_execution": trace,
        }

    async def noeud_creation_ticket(state: MaintenanceState) -> dict:
        """Nœud 5a : Appelle l'outil d'écriture MCP create_ticket dans une session unique."""
        trace = list(state.get("trace_execution") or [])
        eq_id = state.get("equipment_id", "YANMAR-6LY3-01").strip().upper()

        (result,) = await _call_mcp_batch(
            [
                (
                    "create_ticket",
                    {
                        "equipment_id": eq_id,
                        "title": state.get("approved_title", ""),
                        "description": state.get("approved_description", ""),
                        "approval_token": state.get("approval_token", ""),
                    },
                )
            ]
        )

        if result.get("success"):
            ticket_id = (result.get("ticket") or {}).get("ticket_id", "?")
            if result.get("idempotent_replay"):
                trace.append(
                    f"[5/5] Idempotence serveur MCP : ticket existant {ticket_id} retourné (aucun doublon)."
                )
            else:
                trace.append(
                    f"[5/5] Ticket officiel {ticket_id} créé dans la GMAO via MCP."
                )
            status = "ticket_cree"
        else:
            trace.append(
                f"[5/5] Blocage sécurité serveur MCP ({result.get('error_code')}) : {result.get('message')}"
            )
            status = "erreur_securite_mcp"

        return {
            "ticket_result": result,
            "workflow_status": status,
            "trace_execution": trace,
        }

    def aiguiller_apres_validation(state: MaintenanceState) -> str:
        """Transition conditionnelle après l'approbation humaine."""
        if state.get("human_approved"):
            return "creation_ticket"
        return END

    def aiguiller_apres_brouillon(state: MaintenanceState) -> str:
        """Skip human interrupt when running in diagnostic-only fast mode."""
        if not state.get("generate_ticket_draft", True):
            return END
        return "validation_humaine"

    # Assemblage du graphe d'états
    builder = StateGraph(MaintenanceState)
    builder.add_node("diagnostic_rag", noeud_diagnostic_rag)
    builder.add_node("consultation_gmao", noeud_consultation_gmao)
    builder.add_node("redaction_brouillon", noeud_redaction_brouillon)
    builder.add_node("validation_humaine", noeud_validation_humaine)
    builder.add_node("creation_ticket", noeud_creation_ticket)

    builder.add_edge(START, "diagnostic_rag")
    builder.add_edge("diagnostic_rag", "consultation_gmao")
    builder.add_edge("consultation_gmao", "redaction_brouillon")
    builder.add_conditional_edges(
        "redaction_brouillon",
        aiguiller_apres_brouillon,
        {
            "validation_humaine": "validation_humaine",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "validation_humaine",
        aiguiller_apres_validation,
        {
            "creation_ticket": "creation_ticket",
            END: END,
        },
    )
    builder.add_edge("creation_ticket", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)