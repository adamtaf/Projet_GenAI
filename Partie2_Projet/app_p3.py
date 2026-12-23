"""Interface Streamlit de bout en bout — Étape 3 : Orchestration agentique, MCP & HITL (L3.6)."""

import asyncio
import os
import uuid
import streamlit as st
from langgraph.types import Command

from rag_agent import YanmarMultimodalAgent
from workflow_graph import (
    creer_workflow_maintenance,
    generer_jeton_approbation,
)

UPLOAD_DIR = "./temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(
    page_title="Orchestration SAV & GMAO — Yanmar 6LY3 (Étape 3)",
    layout="wide",
)

st.title("Assistant Maintenance Orchestré — Yanmar 6LY3 (LangGraph + MCP)")
st.caption(
    "Diagnostic multimodal (Partie 1) → Consultation GMAO (MCP) → Brouillon de ticket → Approbation humaine contrôlée."
)


@st.cache_resource(show_spinner="Chargement du moteur RAG Multimodal et du graphe LangGraph...")
def init_system():
    rag_engine = YanmarMultimodalAgent()
    graph = creer_workflow_maintenance(rag_engine)
    return rag_engine, graph


try:
    _, maintenance_graph = init_system()
except Exception as e:
    st.error(
        f"Erreur d'initialisation : {e}\n\n"
        "Vérifiez qu'Ollama tourne et que le dossier `chroma_db` de la Partie 1 est présent."
    )
    st.stop()


# Initialisation de l'état de session Streamlit
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"thread_{uuid.uuid4().hex[:8]}"
if "current_state" not in st.session_state:
    st.session_state.current_state = None
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0


def save_uploaded_file(uploaded_file) -> str:
    ext = os.path.splitext(uploaded_file.name)[1]
    unique_name = f"{uuid.uuid4().hex}{ext}"
    dest_path = os.path.join(UPLOAD_DIR, unique_name)
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest_path


# =====================================================================
# BARRE LATÉRALE : CONTEXTE OPÉRATIONNEL & CONTRÔLE D'ACCÈS
# =====================================================================
with st.sidebar:
    st.header("Contexte Opérationnel")

    equipment_id = st.selectbox(
        "Équipement ciblé (GMAO) :",
        options=["YANMAR-6LY3-01", "YANMAR-6LY3-02", "YANMAR-6LY3-03"],
        index=0,
        help="YANMAR-6LY3-02 possède déjà un ticket ouvert de surchauffe pour tester la détection de doublon.",
    )

    user_profiles = {
        "tech_karim (Karim Benali — Technicien)": "tech_karim",
        "sup_nadia (Nadia Mansouri — Superviseur)": "sup_nadia",
        "guest_visitor (Visiteur — Observateur [Sans droit écriture])": "guest_visitor",
    }
    selected_profile = st.selectbox(
        "Opérateur connecté :",
        options=list(user_profiles.keys()),
        index=0,
        help="Choisissez 'guest_visitor' pour démontrer le rejet d'autorisation RBAC côté serveur MCP.",
    )
    user_id = user_profiles[selected_profile]

    selected_model = st.selectbox(
        "Modèle Ollama :",
        options=["qwen2.5:7b", "qwen2.5:3b"],
        index=0,
    )

    st.divider()
    st.subheader("Scénarios rapides")
    if st.button("Alarme pression d'huile (YANMAR-6LY3-01)", use_container_width=True):
        st.session_state["preset_q"] = (
            "Alarme pression d'huile basse au ralenti (0.4 bar mesuré, code défaut P0522). "
            "Quelle est la cause probable et quelle intervention planifier ?"
        )
    if st.button("Surchauffe moteur (Test doublon sur 02)", use_container_width=True):
        st.session_state["preset_q"] = (
            "Le liquide de refroidissement monte à 98°C à plein régime. Faut-il ouvrir un ticket ?"
        )

    st.divider()
    if st.button("🔄 Réinitialiser le workflow", use_container_width=True):
        st.session_state.thread_id = f"thread_{uuid.uuid4().hex[:8]}"
        st.session_state.current_state = None
        st.session_state.uploader_key += 1
        st.rerun()


# =====================================================================
# ÉTAPE A : FORMULAIRE DE DIAGNOSTIC MULTIMODAL
# =====================================================================
with st.form("form_incident"):
    question_input = st.text_area(
        "Symptôme constaté ou question technique :",
        value=st.session_state.get("preset_q", ""),
        placeholder="Ex : Chute de pression d'huile au ralenti, code P0522...",
        height=90,
    )

    col_up1, col_up2 = st.columns(2)
    with col_up1:
        uploaded_image = st.file_uploader(
            "Photo pièce / schéma (Recherche visuelle CLIP) :",
            type=["png", "jpg", "jpeg", "webp"],
            key=f"img_{st.session_state.uploader_key}",
        )
    with col_up2:
        uploaded_txt = st.file_uploader(
            "Rapport d'incident (.txt) :",
            type=["txt"],
            key=f"txt_{st.session_state.uploader_key}",
        )

    submitted = st.form_submit_button("🔍 Lancer l'analyse et préparer le ticket", type="primary")

if submitted:
    if not question_input.strip() and not uploaded_image and not uploaded_txt:
        st.warning("Veuillez saisir un symptôme ou joindre un fichier.")
    else:
        # Nouveau thread_id pour chaque nouvelle analyse
        new_thread = f"thread_{uuid.uuid4().hex[:8]}"
        st.session_state.thread_id = new_thread

        img_path = save_uploaded_file(uploaded_image) if uploaded_image else None
        txt_path = save_uploaded_file(uploaded_txt) if uploaded_txt else None

        initial_state = {
            "question": question_input.strip() or "Analyse des fichiers joints et diagnostic.",
            "equipment_id": equipment_id,
            "user_id": user_id,
            "model_name": selected_model,
            "query_image_path": img_path,
            "incident_txt_path": txt_path,
            "trace_execution": [],
        }

        config = {"configurable": {"thread_id": new_thread}}

        with st.spinner("Exécution du workflow (RAG Multimodal → MCP GMAO → Brouillon)..."):
            try:
                result_state = asyncio.run(
                    maintenance_graph.ainvoke(initial_state, config=config)
                )
                st.session_state.current_state = result_state
            except Exception as e:
                st.error(f" Erreur lors de l'exécution du graphe : {e}")
                st.info(
                    "Assurez-vous que le serveur MCP (`python maintenance_mcp_server.py`) "
                    "tourne sur `http://127.0.0.1:8000/mcp`."
                )


# =====================================================================
# ÉTAPE B : RESTITUTION DU WORKFLOW & APPROBATION HUMAINE (HITL)
# =====================================================================
state = st.session_state.current_state

if state:
    st.divider()

    # 1. Trace d'exécution du graphe LangGraph
    st.subheader("Progression du Workflow LangGraph")
    for step_log in state.get("trace_execution", []):
        st.markdown(f"- {step_log}")

    # 2. Colonnes Diagnostic RAG (Partie 1) + Contexte GMAO (MCP)
    col_diag, col_gmao = st.columns([1.3, 1])

    with col_diag:
        st.subheader("Diagnostic Technique (Manuel Yanmar 6LY3)")
        st.markdown(state.get("diagnostic_rag", ""))

        images = state.get("manual_images", [])
        if images:
            with st.expander(f"Pages / schémas sources du manuel ({len(images)})", expanded=False):
                cols = st.columns(min(len(images), 3))
                for c, img in zip(cols, images[:3]):
                    if os.path.exists(img["path"]):
                        c.image(
                            img["path"],
                            caption=f"Page {img['page']} — {img['reason']}",
                            use_container_width=True,
                        )

    with col_gmao:
        st.subheader(f"Contexte GMAO via MCP ({state.get('equipment_id')})")

        open_tickets = state.get("open_tickets", [])
        st.markdown(f"**Tickets déjà ouverts ({len(open_tickets)}) :**")
        if open_tickets:
            for tk in open_tickets:
                st.warning(f"**{tk['ticket_id']}** — {tk['title']} *(Statut : {tk['status']})*")
        else:
            st.info("Aucun ticket ouvert actuellement sur cet équipement.")

        history = state.get("equipment_history", [])
        st.markdown(f"**Historique des interventions ({len(history)}) :**")
        if history:
            for item in history:
                st.markdown(f"- **{item['date']}** ({item['type']}) : {item['details']}")
        else:
            st.caption("Aucun historique enregistré.")

    st.divider()

    # 3. Panneau d'approbation humaine (si le graphe est interrompu avant création)
    status = state.get("workflow_status")
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    if status == "en_attente_validation":
        st.subheader("⏸ Validation Humaine Requise (Human-in-the-Loop)")

        if state.get("doublon_potentiel"):
            st.warning(
                f" **Alerte Doublon Potentiel détectée par l'agent :** "
                f"{state.get('justification_doublon')}"
            )

        st.info(
            f"Le workflow est suspendu. Relisez ou ajustez le brouillon ci-dessous avant d'autoriser "
            f"l'appel MCP `create_ticket` au nom de **`{state.get('user_id')}`**."
        )

        edited_title = st.text_input(
            "Titre du ticket à créer :",
            value=state.get("draft_title", ""),
            key="edit_draft_title",
        )
        edited_desc = st.text_area(
            "Description détaillée pour le mécanicien :",
            value=state.get("draft_description", ""),
            height=150,
            key="edit_draft_desc",
        )

        c_btn1, c_btn2, c_btn3 = st.columns([1.2, 1, 1.5])

        with c_btn1:
            btn_approve = st.button(
                "Approuver et créer le ticket",
                type="primary",
                use_container_width=True,
            )
        with c_btn2:
            btn_reject = st.button(
                "Rejeter le brouillon",
                use_container_width=True,
            )
        with c_btn3:
            btn_tamper = st.button(
                "🧪 Tester sécurité (Altérer texte après signature)",
                help="Simule une modification non autorisée du titre après calcul du jeton HMAC.",
                use_container_width=True,
            )

        if btn_approve or btn_tamper:
            # Génération du jeton lié cryptographiquement au contenu exact approuvé
            token = generer_jeton_approbation(
                user_id=state.get("user_id", ""),
                equipment_id=state.get("equipment_id", ""),
                title=edited_title,
                description=edited_desc,
            )
            title_to_send = (
                f"{edited_title} [MODIFIÉ ILLÉGALEMENT]" if btn_tamper else edited_title
            )

            with st.spinner("Reprise du workflow et contrôle côté serveur MCP..."):
                resumed_state = asyncio.run(
                    maintenance_graph.ainvoke(
                        Command(
                            resume={
                                "approved": True,
                                "title": title_to_send,
                                "description": edited_desc,
                                "approval_token": token,
                            }
                        ),
                        config=config,
                    )
                )
                st.session_state.current_state = resumed_state
                st.rerun()

        if btn_reject:
            resumed_state = asyncio.run(
                maintenance_graph.ainvoke(
                    Command(resume={"approved": False}),
                    config=config,
                )
            )
            st.session_state.current_state = resumed_state
            st.rerun()

    # 4. Résultat final après reprise du workflow
    elif status == "ticket_cree":
        ticket_res = state.get("ticket_result", {})
        ticket_obj = ticket_res.get("ticket", {})

        if ticket_res.get("idempotent_replay"):
            st.warning(f"{ticket_res.get('message')}")
        else:
            st.success(f"{ticket_res.get('message')}")

        st.json(ticket_obj)

        # Bouton permettant de démontrer l'idempotence en direct
        if st.button("🔁 Tester l'idempotence (Renvoyer exactement la même requête MCP)"):
            import asyncio as _asyncio
            from workflow_graph import _get_mcp_tools_map, _parse_mcp_tool_output

            async def _replay():
                tools = await _get_mcp_tools_map()
                raw = await tools["create_ticket"].ainvoke(
                    {
                        "equipment_id": state.get("equipment_id"),
                        "title": state.get("approved_title"),
                        "description": state.get("approved_description"),
                        "approval_token": state.get("approval_token"),
                    }
                )
                return _parse_mcp_tool_output(raw)

            replay_res = _asyncio.run(_replay())
            st.info(f"Réponse du serveur MCP lors du rejeu : **{replay_res.get('message')}**")
            st.json(replay_res)

    elif status == "erreur_securite_mcp":
        ticket_res = state.get("ticket_result", {})
        st.error(
            f"🛡️ **Blocage de sécurité confirmé par le serveur MCP** "
            f"(`{ticket_res.get('error_code')}`) : {ticket_res.get('message')}"
        )

    elif status == "rejete_par_humain":
        st.warning("Le brouillon de ticket a été annulé par l'opérateur. Aucune action effectuée dans la GMAO.")