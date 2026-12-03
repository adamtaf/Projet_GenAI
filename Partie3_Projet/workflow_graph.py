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

import hashlib
import hmac
import json
import os
from typing import Literal, TypedDict

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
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

    # Sorties de l'étape 1 (RAG Multimodal Partie 1)
    diagnostic_rag: str
    manual_images: list[dict]
    rag_steps: list[dict]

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


async def _get_mcp_tools_map() -> dict:
    """Connecte le client MCP au serveur de maintenance et retourne les outils indexés par nom."""
    client = MultiServerMCPClient(
        {"maintenance": {"transport": "http", "url": MCP_SERVER_URL}}
    )
    tools = await client.get_tools()
    return {t.name: t for t in tools}


# =====================================================================
# 3. DÉFINITION DES NŒUDS DU GRAPHE LANGGRAPH (L3.1)
# =====================================================================

def creer_workflow_maintenance(rag_engine: YanmarMultimodalAgent):
    """Construit et compile le graphe LangGraph avec persistance mémoire (MemorySaver)."""

    def noeud_diagnostic_rag(state: MaintenanceState) -> dict:
        """Nœud 1 : Exécute le diagnostic multimodal (Manuel Yanmar + CLIP + Rapport .txt)."""
        trace = list(state.get("trace_execution") or [])
        res = rag_engine.diagnose(
            question=state.get("question", ""),
            query_image_path=state.get("query_image_path"),
            incident_txt_path=state.get("incident_txt_path"),
            model_name=state.get("model_name", DEFAULT_OLLAMA_MODEL),
        )
        trace.append("✅ [1/5] Diagnostic RAG multimodal effectué (Manuel Yanmar 6LY3).")
        return {
            "diagnostic_rag": res["diagnostic"],
            "manual_images": res["images"],
            "rag_steps": res["steps"],
            "workflow_status": "en_cours",
            "trace_execution": trace,
        }

    async def noeud_consultation_gmao(state: MaintenanceState) -> dict:
        """Nœud 2 : Consulte l'historique et les tickets ouverts via le serveur MCP."""
        trace = list(state.get("trace_execution") or [])
        eq_id = state.get("equipment_id", "YANMAR-6LY3-01").strip().upper()

        tools_map = await _get_mcp_tools_map()
        history_tool = tools_map.get("get_equipment_history")
        tickets_tool = tools_map.get("get_open_tickets")

        if not history_tool or not tickets_tool:
            raise LookupError(
                f"Outils MCP de lecture introuvables. Disponibles : {list(tools_map.keys())}"
            )

        raw_hist = await history_tool.ainvoke({"equipment_id": eq_id})
        raw_tickets = await tickets_tool.ainvoke({"equipment_id": eq_id})

        hist_data = _parse_mcp_tool_output(raw_hist)
        tickets_data = _parse_mcp_tool_output(raw_tickets)

        history_list = hist_data.get("history", [])
        open_tickets_list = tickets_data.get("open_tickets", [])

        trace.append(
            f"✅ [2/5] Consultation MCP GMAO pour {eq_id} : "
            f"{len(history_list)} intervention(s) passée(s), {len(open_tickets_list)} ticket(s) ouvert(s)."
        )
        return {
            "equipment_history": history_list,
            "open_tickets": open_tickets_list,
            "trace_execution": trace,
        }

    def noeud_redaction_brouillon(state: MaintenanceState) -> dict:
        """Nœud 3 : Génère un brouillon structuré de ticket à partir du diagnostic et de la GMAO."""
        trace = list(state.get("trace_execution") or [])
        eq_id = state.get("equipment_id", "YANMAR-6LY3-01").strip().upper()

        llm = ChatOllama(
            model=state.get("model_name", DEFAULT_OLLAMA_MODEL),
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )
        structured_llm = llm.with_structured_output(BrouillonTicket)

        prompt = f"""Tu es un ingénieur de maintenance préparant un brouillon de ticket GMAO pour l'équipement {eq_id}.
À partir du diagnostic technique et du contexte GMAO ci-dessous, rédige un brouillon clair, précis et actionnable.

--- DEMANDE INITIALE ---
{state.get('question', '')}

--- DIAGNOSTIC TECHNIQUE (MANUEL YANMAR 6LY3) ---
{state.get('diagnostic_rag', '')}

--- HISTORIQUE DES INTERVENTIONS PASSÉES (GMAO) ---
{json.dumps(state.get('equipment_history', []), ensure_ascii=False, indent=2)}

--- TICKETS ACTUELLEMENT OUVERTS (GMAO) ---
{json.dumps(state.get('open_tickets', []), ensure_ascii=False, indent=2)}

Consignes :
- Le titre doit commencer par [{eq_id}].
- La description doit résumer le symptôme, les valeurs/pages du manuel citées et les vérifications à réaliser par le mécanicien.
- Vérifie si un ticket ouvert porte déjà sur le même problème (doublon_potentiel).
"""
        brouillon: BrouillonTicket = structured_llm.invoke(
            [
                SystemMessage(content="Tu génères uniquement des brouillons structurés en français."),
                HumanMessage(content=prompt),
            ]
        )

        trace.append(
            "⏸️ [3/5] Brouillon de ticket généré. En attente d'approbation humaine explicite."
        )
        return {
            "draft_title": brouillon.title,
            "draft_description": brouillon.description,
            "doublon_potentiel": brouillon.doublon_potentiel,
            "justification_doublon": brouillon.justification_doublon,
            "workflow_status": "en_attente_validation",
            "trace_execution": trace,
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
            trace.append("❌ [4/5] Brouillon rejeté par l'opérateur humain. Aucune écriture MCP.")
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
            f"✍️ [4/5] Brouillon approuvé et signé par '{state.get('user_id')}'."
        )
        return {
            "human_approved": True,
            "approved_title": approved_title,
            "approved_description": approved_description,
            "approval_token": approval_token,
            "trace_execution": trace,
        }

    async def noeud_creation_ticket(state: MaintenanceState) -> dict:
        """Nœud 5a : Appelle l'outil d'écriture MCP create_ticket avec le jeton signé."""
        trace = list(state.get("trace_execution") or [])
        eq_id = state.get("equipment_id", "YANMAR-6LY3-01").strip().upper()

        tools_map = await _get_mcp_tools_map()
        create_tool = tools_map.get("create_ticket")
        if not create_tool:
            raise LookupError("L'outil MCP 'create_ticket' est introuvable sur le serveur.")

        raw_res = await create_tool.ainvoke(
            {
                "equipment_id": eq_id,
                "title": state.get("approved_title", ""),
                "description": state.get("approved_description", ""),
                "approval_token": state.get("approval_token", ""),
            }
        )
        result = _parse_mcp_tool_output(raw_res)

        if result.get("success"):
            ticket_id = (result.get("ticket") or {}).get("ticket_id", "?")
            if result.get("idempotent_replay"):
                trace.append(
                    f"♻️ [5/5] Idempotence serveur MCP : ticket existant {ticket_id} retourné (aucun doublon)."
                )
            else:
                trace.append(
                    f"🚀 [5/5] Ticket officiel {ticket_id} créé dans la GMAO via MCP."
                )
            status = "ticket_cree"
        else:
            trace.append(
                f"🛡️ [5/5] Blocage sécurité serveur MCP ({result.get('error_code')}) : {result.get('message')}"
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
    builder.add_edge("redaction_brouillon", "validation_humaine")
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