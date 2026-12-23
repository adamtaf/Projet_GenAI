"""Interface Streamlit MAINTiDOC — Étape 2 (Multimodal, VLM, Reranker) + Étape 3 (LangGraph, MCP, HITL).

Améliorations UX & performance :
- Streaming token-par-token du diagnostic (fin de l'écran figé)
- Suivi d'exécution temps réel avec chronomètre par étape (`st.status` + `st.progress`)
- Détection en direct d'Ollama (modèles réellement installés) et du serveur MCP (`127.0.0.1:8000`)
- Réutilisation du résultat streamé dans LangGraph (zéro double appel LLM)
- Interface moderne compatible thème clair / sombre
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time
import urllib.request
import uuid

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from langgraph.types import Command

from clip_embeddings import get_device
from rag_agent import OLLAMA_BASE_URL, YanmarMultimodalAgent
from workflow_graph import (
    _call_mcp_batch,
    creer_workflow_maintenance,
    generer_jeton_approbation,
)

UPLOAD_DIR = "./temp_uploads"
DEMO_IMAGE_PATH = "./demo_images/yanmar_6ly3_fault_demo.jpg"
REPORTS_METRICS_PATH = "./reports/reranker_metrics.json"
REPORTS_MD_PATH = "./reports/reranker_comparison.md"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(
    page_title="MAINTiDOC — Yanmar 6LY3",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# STYLE UI (adaptatif clair / sombre)
# =====================================================================
st.markdown(
    """
    <style>
    .block-container { padding-top: 4.25rem; padding-bottom: 2.5rem; max-width: 1400px; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.4rem; }
    .pill {
        display: inline-flex; align-items: center; gap: 0.35rem;
        padding: 0.2rem 0.65rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600;
        border: 1px solid rgba(148,163,184,0.35);
        background: rgba(148,163,184,0.10);
    }
    .pill-ok { border-color: rgba(34,197,94,0.45); background: rgba(34,197,94,0.12); color: #16a34a; }
    .pill-warn { border-color: rgba(234,179,8,0.5); background: rgba(234,179,8,0.12); color: #ca8a04; }
    .pill-err { border-color: rgba(239,68,68,0.45); background: rgba(239,68,68,0.12); color: #dc2626; }
    .section-card {
        border: 1px solid rgba(148,163,184,0.28);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.9rem;
        background: rgba(148,163,184,0.04);
    }
    .timing-badge {
        display: inline-block; padding: 0.15rem 0.5rem; border-radius: 6px;
        font-size: 0.75rem; font-weight: 600;
        background: rgba(56,189,248,0.14); border: 1px solid rgba(56,189,248,0.3);
        margin-right: 0.35rem; margin-bottom: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# VÉRIFICATIONS SANTÉ DES SERVICES (rapides, non bloquantes)
# =====================================================================
@st.cache_data(ttl=15, show_spinner=False)
def check_ollama_models() -> tuple[bool, list[str]]:
    try:
        url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return True, models
    except Exception:
        return False, []


@st.cache_data(ttl=8, show_spinner=False)
def check_mcp_online(host: str = "127.0.0.1", port: int = 8000) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.6):
            return True
    except OSError:
        return False


@st.cache_resource(show_spinner="Initialisation de l'index Yanmar 6LY3 et du graphe LangGraph...")
def init_system():
    rag_engine = YanmarMultimodalAgent()
    graph = creer_workflow_maintenance(rag_engine)
    return rag_engine, graph


def save_uploaded_file(uploaded_file) -> str:
    ext = os.path.splitext(uploaded_file.name)[1]
    unique_name = f"{uuid.uuid4().hex}{ext}"
    dest_path = os.path.join(UPLOAD_DIR, unique_name)
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest_path


def _badge_html(label: str, state: str = "neutral") -> str:
    cls = {"ok": "pill pill-ok", "warn": "pill pill-warn", "err": "pill pill-err"}.get(state, "pill")
    return f'<span class="{cls}">{label}</span>'


def _conf_badge(conf: str) -> str:
    mapping = {
        "eleve": ("Confiance élevée", "ok"),
        "moyen": ("Confiance moyenne", "warn"),
        "faible": ("Confiance faible", "err"),
    }
    txt, st_cls = mapping.get(str(conf).lower(), ("Confiance inconnue", "neutral"))
    return _badge_html(txt, st_cls)


def _enable_auto_scroll(anchor_id: str = "maintidoc-stream-anchor") -> None:
    """Active le défilement automatique fluide vers le bas tant que l'ancre de génération existe."""
    components.html(
        f"""
        <script>
        (function() {{
          const parentDoc = window.parent.document;
          const scrollToBottom = () => {{
            const anchor = parentDoc.getElementById("{anchor_id}");
            if (anchor) {{
              anchor.scrollIntoView({{ behavior: "smooth", block: "end" }});
              return true;
            }}
            return false;
          }};

          const candidates = [
            parentDoc.querySelector('[data-testid="stMain"]'),
            parentDoc.querySelector('[data-testid="stAppViewContainer"]'),
            parentDoc.querySelector('section.main'),
          ].filter(Boolean);

          // Nettoie tout ancien observer/timer d'une génération précédente
          if (window.parent.__maintidocScrollTimer) {{
            window.parent.clearInterval(window.parent.__maintidocScrollTimer);
          }}
          if (window.parent.__maintidocScrollObserver) {{
            window.parent.__maintidocScrollObserver.disconnect();
          }}

          const target = candidates[0] || parentDoc.body;
          const forceScroll = () => {{
            if (!scrollToBottom()) return false;
            candidates.forEach(el => {{ el.scrollTop = el.scrollHeight; }});
            return true;
          }};

          forceScroll();
          let ticks = 0;
          const timer = window.parent.setInterval(() => {{
            ticks += 1;
            const alive = forceScroll();
            if (!alive || ticks > 600) {{
              window.parent.clearInterval(timer);
            }}
          }}, 180);
          window.parent.__maintidocScrollTimer = timer;

          const observer = new MutationObserver(() => {{
            if (!parentDoc.getElementById("{anchor_id}")) {{
              observer.disconnect();
              return;
            }}
            forceScroll();
          }});
          observer.observe(target, {{ childList: true, subtree: true, characterData: true }});
          window.parent.__maintidocScrollObserver = observer;
          window.parent.setTimeout(() => observer.disconnect(), 120000);
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


# Initialisation de l'état de session
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"thread_{uuid.uuid4().hex[:8]}"
if "current_state" not in st.session_state:
    st.session_state.current_state = None
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "preset_q" not in st.session_state:
    st.session_state.preset_q = ""

# Chargement du moteur RAG + graphe
try:
    rag_engine, maintenance_graph = init_system()
except Exception as e:
    st.error(
        f"Erreur d'initialisation du moteur RAG : {e}\n\n"
        "Vérifiez que le dossier `chroma_db` est présent dans `Partie2_Projet`."
    )
    st.stop()

device = get_device()
ollama_ok, installed_models = check_ollama_models()
mcp_ok = check_mcp_online()

# Séparation modèles LLM texte vs modèles VLM installés
text_models = [m for m in installed_models if "vl" not in m.lower() and "embed" not in m.lower()]
vlm_models = [m for m in installed_models if "vl" in m.lower() or "vision" in m.lower()]
if not text_models:
    text_models = ["qwen2.5:7b", "qwen2.5:3b"]

# =====================================================================
# BARRE LATÉRALE
# =====================================================================
with st.sidebar:
    st.markdown("### État des services")
    c_s1, c_s2 = st.columns(2)
    c_s1.markdown(
        _badge_html("Ollama OK" if ollama_ok else "Ollama OFF", "ok" if ollama_ok else "err"),
        unsafe_allow_html=True,
    )
    c_s2.markdown(
        _badge_html("MCP OK" if mcp_ok else "MCP OFF", "ok" if mcp_ok else "err"),
        unsafe_allow_html=True,
    )
    st.caption(f"Calcul local : **`{device.upper()}`** · Chunks : **{rag_engine.hybrid_retriever.num_docs}**")
    if not mcp_ok:
        st.caption("Lancez `python maintenance_mcp_server.py` pour activer la GMAO.")
    if st.button("Actualiser l'état", use_container_width=True):
        check_ollama_models.clear()
        check_mcp_online.clear()
        st.rerun()

    st.divider()
    st.markdown("### Contexte GMAO")

    equipment_id = st.selectbox(
        "Équipement ciblé :",
        options=["YANMAR-6LY3-01", "YANMAR-6LY3-02", "YANMAR-6LY3-03"],
        index=0,
        help="YANMAR-6LY3-02 contient déjà un ticket ouvert (surchauffe) pour tester la détection de doublon.",
    )

    user_profiles = {
        "tech_karim — Technicien": "tech_karim",
        "sup_nadia — Superviseur": "sup_nadia",
        "guest_visitor — Observateur (lecture seule)": "guest_visitor",
    }
    selected_profile = st.selectbox(
        "Opérateur connecté :",
        options=list(user_profiles.keys()),
        index=0,
    )
    user_id = user_profiles[selected_profile]

    st.divider()
    st.markdown("### Pipeline et vitesse")

    selected_model = st.selectbox(
        "LLM de synthèse (Ollama) :",
        options=text_models,
        index=0,
    )

    reranker_options = {
        "Adapté (fine-tuné Yanmar)": "adapted",
        "Initial (pré-entraîné)": "initial",
        "Sans reranker (plus rapide)": "none",
    }
    selected_reranker_label = st.selectbox(
        "Reranker Cross-Encoder :",
        options=list(reranker_options.keys()),
        index=0,
    )
    reranker_mode = reranker_options[selected_reranker_label]

    generate_ticket_draft = st.toggle(
        "Préparer un brouillon de ticket MCP",
        value=True,
        help="Désactivez pour un diagnostic pur rapide sans appel GMAO.",
    )
    use_clip_text_search = st.toggle(
        "Recherche schémas CLIP (texte → image)",
        value=False,
        help="Activez pour chercher aussi des schémas via CLIP à partir du texte (la photo jointe utilise toujours CLIP).",
    )

    with st.expander("Options VLM (photos jointes)", expanded=False):
        vlm_choices: dict[str, tuple[str, str]] = {}
        for vm in vlm_models:
            vlm_choices[f"Ollama ({vm})"] = ("ollama", vm)
        vlm_choices.setdefault("Ollama (qwen2.5vl:7b)", ("ollama", "qwen2.5vl:7b"))
        vlm_choices.setdefault("Ollama (qwen2.5vl:3b)", ("ollama", "qwen2.5vl:3b"))
        vlm_choices["HuggingFace MPS (Qwen2.5-VL-3B)"] = ("hf_mps", "Qwen/Qwen2.5-VL-3B-Instruct")
        selected_vlm_label = st.selectbox("Modèle VLM :", options=list(vlm_choices.keys()), index=0)
        vlm_backend, vlm_model = vlm_choices[selected_vlm_label]
        if not vlm_models and vlm_backend == "ollama":
            st.caption(f"Aucun VLM détecté dans Ollama (`ollama pull {vlm_model}`). Repli CLIP automatique.")

    st.divider()
    if st.button("Nouvelle session / Réinitialiser", use_container_width=True):
        st.session_state.thread_id = f"thread_{uuid.uuid4().hex[:8]}"
        st.session_state.current_state = None
        st.session_state.preset_q = ""
        st.session_state.uploader_key += 1
        st.rerun()


# =====================================================================
# ONGLETS PRINCIPAUX
# =====================================================================
tab_app, tab_metrics = st.tabs(
    ["Diagnostic et orchestration MCP", "Benchmark Reranker (L2.5)"]
)

# =====================================================================
# ONGLET 1 : DIAGNOSTIC STREAMÉ + WORKFLOW MCP / HITL
# =====================================================================
with tab_app:
    # Scénarios rapides en 1 clic
    st.caption("Scénarios de démonstration rapides :")
    q_c1, q_c2, q_c3 = st.columns(3)
    if q_c1.button("Alarme pression d'huile (P0522)", use_container_width=True):
        st.session_state.preset_q = (
            "Alarme pression d'huile basse au ralenti (0.4 bar mesuré, code défaut P0522). "
            "Quelle est la cause probable et quelle intervention planifier ?"
        )
    if q_c2.button("Surchauffe refroidissement (98°C)", use_container_width=True):
        st.session_state.preset_q = (
            "Le liquide de refroidissement monte à 98°C à plein régime. Faut-il ouvrir un ticket ?"
        )
    if q_c3.button("Jeu aux soupapes et couples", use_container_width=True):
        st.session_state.preset_q = (
            "Quelle est la valeur du jeu aux soupapes d'admission et d'échappement sur le Yanmar 6LY3 ?"
        )

    with st.form("form_incident", clear_on_submit=False):
        question_input = st.text_area(
            "Symptôme constaté ou question technique :",
            value=st.session_state.preset_q,
            placeholder="Ex : Chute de pression d'huile au ralenti, code P0522, fuite détectée...",
            height=90,
        )

        col_up1, col_up2 = st.columns(2)
        with col_up1:
            uploaded_image = st.file_uploader(
                "Photo pièce / schéma (VLM + CLIP)",
                type=["png", "jpg", "jpeg", "webp"],
                key=f"img_{st.session_state.uploader_key}",
            )
            use_demo_image = False
            if os.path.exists(DEMO_IMAGE_PATH):
                use_demo_image = st.checkbox(
                    "Utiliser la photo de démonstration (yanmar_6ly3_fault_demo.jpg)",
                    value=False,
                    key=f"demo_img_{st.session_state.uploader_key}",
                )
        with col_up2:
            uploaded_txt = st.file_uploader(
                "Rapport d'incident (.txt)",
                type=["txt"],
                key=f"txt_{st.session_state.uploader_key}",
            )

        submitted = st.form_submit_button(
            "Lancer l'analyse en streaming" + (" + brouillon MCP" if generate_ticket_draft else ""),
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not question_input.strip() and not uploaded_image and not use_demo_image and not uploaded_txt:
            st.warning("Veuillez saisir un symptôme ou joindre un fichier.")
        elif not ollama_ok:
            st.error(
                f"Ollama est inaccessible sur `{OLLAMA_BASE_URL}`. Démarrez Ollama puis relancez."
            )
        elif generate_ticket_draft and not mcp_ok:
            st.warning(
                "Le serveur MCP GMAO est hors ligne (`127.0.0.1:8000`). "
                "Lancez `python maintenance_mcp_server.py` ou désactivez l'option 'Préparer un brouillon de ticket MCP'."
            )
        else:
            st.session_state.preset_q = question_input
            new_thread = f"thread_{uuid.uuid4().hex[:8]}"
            st.session_state.thread_id = new_thread

            if uploaded_image:
                img_path = save_uploaded_file(uploaded_image)
            elif use_demo_image and os.path.exists(DEMO_IMAGE_PATH):
                img_path = DEMO_IMAGE_PATH
            else:
                img_path = None
            txt_path = save_uploaded_file(uploaded_txt) if uploaded_txt else None
            clean_q = question_input.strip() or "Analyse des fichiers joints et diagnostic."

            # Zone de streaming temps réel (aucun gel d'interface !)
            live_status = st.status("Exécution du pipeline MAINTiDOC...", expanded=True)
            progress = st.progress(0.05)
            live_answer_box = st.empty()
            scroll_anchor_box = st.empty()
            t_global = time.perf_counter()

            try:
                # 1. Recherche hybride + CLIP + VLM + Reranker
                with live_status:
                    st.write("**1/4** Recherche documentaire hybride (bge-m3 + BM25)" + (
                        " + analyse visuelle VLM/CLIP" if img_path else ""
                    ) + f" + reranker `{reranker_mode}`...")

                prep = rag_engine.prepare_context(
                    question=clean_q,
                    query_image_path=img_path,
                    incident_txt_path=txt_path,
                    reranker_mode=reranker_mode,
                    vlm_backend=vlm_backend,
                    vlm_model=vlm_model,
                    use_clip_text_search=use_clip_text_search,
                )
                t_retr = prep["timings"].get("retrieval_total", 0.0)
                progress.progress(0.30)
                with live_status:
                    pages_found = [str(img["page"]) for img in prep["images"][:5]]
                    st.write(
                        f"**1/4** Terminé — contexte prêt en **{t_retr:.2f}s** — "
                        f"pages sources : {', '.join(pages_found) or 'aucune'}."
                    )
                    st.write(f"**2/4** Génération en streaming avec `{selected_model}`...")

                # 2. Streaming token par token avec défilement automatique fluide
                t_llm0 = time.perf_counter()
                streamed_chunks: list[str] = []
                scroll_anchor_box.markdown(
                    '<div id="maintidoc-stream-anchor" style="height:24px;"></div>',
                    unsafe_allow_html=True,
                )
                _enable_auto_scroll("maintidoc-stream-anchor")
                with live_answer_box.container():
                    st.markdown("#### Diagnostic en cours de génération")
                    ans_placeholder = st.empty()
                    for token in rag_engine.stream_answer(
                        prep["full_prompt"], model_name=selected_model
                    ):
                        streamed_chunks.append(token)
                        ans_placeholder.markdown("".join(streamed_chunks) + "▌")
                    full_answer = "".join(streamed_chunks).strip()
                    ans_placeholder.markdown(full_answer)

                t_llm = round(time.perf_counter() - t_llm0, 2)
                prep["timings"]["llm_generation"] = t_llm
                rag_result = rag_engine.build_structured_result(prep, full_answer)
                progress.progress(0.65)
                with live_status:
                    st.write(f"**2/4** Terminé — diagnostic généré en **{t_llm:.2f}s**.")

                # 3. Exécution du reste du graphe LangGraph (MCP + Brouillon) sans double appel LLM
                initial_state = {
                    "question": clean_q,
                    "equipment_id": equipment_id,
                    "user_id": user_id,
                    "model_name": selected_model,
                    "query_image_path": img_path,
                    "incident_txt_path": txt_path,
                    "reranker_mode": reranker_mode,
                    "vlm_backend": vlm_backend,
                    "vlm_model": vlm_model,
                    "use_clip_text_search": use_clip_text_search,
                    "generate_ticket_draft": generate_ticket_draft,
                    "precomputed_rag": rag_result,
                    "trace_execution": [],
                    "step_timings": {"diagnostic_rag": round(t_retr + t_llm, 2)},
                }
                config = {"configurable": {"thread_id": new_thread}}

                async def _run_graph_stream():
                    async for update in maintenance_graph.astream(
                        initial_state, config=config, stream_mode="updates"
                    ):
                        for node_name, node_data in update.items():
                            if node_name == "consultation_gmao":
                                progress.progress(0.82)
                                dur = (node_data.get("step_timings") or {}).get("consultation_gmao", 0.0)
                                with live_status:
                                    st.write(f"**3/4** Terminé — contexte GMAO chargé via MCP en **{dur:.2f}s**.")
                            elif node_name == "redaction_brouillon":
                                progress.progress(0.95)
                                dur = (node_data.get("step_timings") or {}).get("redaction_brouillon", 0.0)
                                with live_status:
                                    st.write(
                                        f"**4/4** Terminé — brouillon de ticket prêt en **{dur:.2f}s**."
                                        if generate_ticket_draft
                                        else "**4/4** Mode diagnostic rapide terminé."
                                    )
                    snap = await maintenance_graph.aget_state(config)
                    return dict(snap.values)

                if generate_ticket_draft:
                    with live_status:
                        st.write("**3/4** Consultation MCP GMAO (session unique)...")
                    result_state = asyncio.run(_run_graph_stream())
                else:
                    result_state = {
                        "question": clean_q,
                        "equipment_id": equipment_id,
                        "user_id": user_id,
                        "diagnostic_rag": rag_result["diagnostic"],
                        "structured_diagnostic": rag_result["structured_output"],
                        "vlm_analysis": rag_result["vlm_analysis"],
                        "manual_images": rag_result["images"],
                        "rag_steps": rag_result["steps"],
                        "step_timings": {
                            "retrieval": t_retr,
                            "llm_generation": t_llm,
                        },
                        "workflow_status": "diagnostic_seulement",
                        "trace_execution": [
                            f"[1/2] Recherche hybride + reranker `{reranker_mode}` ({t_retr:.2f}s).",
                            f"[2/2] Diagnostic streamé avec `{selected_model}` ({t_llm:.2f}s).",
                        ],
                    }

                total_elapsed = round(time.perf_counter() - t_global, 2)
                result_state.setdefault("step_timings", {})["total"] = total_elapsed
                st.session_state.current_state = result_state

                progress.progress(1.0)
                live_status.update(
                    label=f"Pipeline terminé en {total_elapsed:.2f}s",
                    state="complete",
                    expanded=False,
                )
                scroll_anchor_box.empty()
                live_answer_box.empty()
                progress.empty()
            except Exception as e:
                scroll_anchor_box.empty()
                live_status.update(label=f"Erreur : {e}", state="error", expanded=True)
                st.error(f"Erreur lors de l'exécution : {e}")

    # =================================================================
    # AFFICHAGE DES RÉSULTATS
    # =================================================================
    state = st.session_state.current_state
    if state:
        st.divider()

        # Bandeau de temps d'exécution par étape
        timings = state.get("step_timings") or {}
        if timings:
            badges = "".join(
                f'<span class="timing-badge">{k}: {v:.2f}s</span>'
                for k, v in timings.items()
            )
            st.markdown(f"**Temps d'exécution :** {badges}", unsafe_allow_html=True)

        with st.expander("Trace d'exécution LangGraph", expanded=False):
            for step_log in state.get("trace_execution", []):
                st.markdown(f"- {step_log}")

        # Analyse VLM (si image jointe)
        vlm_data = state.get("vlm_analysis")
        if vlm_data:
            with st.expander("Analyse visuelle VLM (Qwen2.5-VL)", expanded=True):
                vc1, vc2 = st.columns([2.2, 1])
                with vc1:
                    st.markdown(f"**Composant identifié :** {vlm_data.get('composant_identifie')}")
                    st.markdown(f"**Description :** {vlm_data.get('description_technique')}")
                    if vlm_data.get("anomalies_visuelles"):
                        st.markdown(
                            "**Anomalies visuelles :** " + ", ".join(vlm_data["anomalies_visuelles"])
                        )
                with vc2:
                    st.markdown(_conf_badge(vlm_data.get("confiance", "moyen")), unsafe_allow_html=True)
                    st.caption(f"Backend : `{vlm_data.get('backend_utilise')}`")
                if vlm_data.get("ambiguite_detectee"):
                    st.warning(f"**Ambiguïté visuelle :** {vlm_data.get('raison_ambiguite', '')}")

        has_gmao = state.get("workflow_status") != "diagnostic_seulement"
        if has_gmao:
            col_diag, col_gmao = st.columns([1.35, 1])
        else:
            col_diag, col_gmao = st.container(), None

        with col_diag:
            struct_out = state.get("structured_diagnostic") or {}
            header_c1, header_c2 = st.columns([2.5, 1])
            header_c1.subheader("Diagnostic technique")
            if struct_out:
                header_c2.markdown(
                    f"<div style='text-align:right;margin-top:0.5rem'>{_conf_badge(struct_out.get('niveau_confiance', 'moyen'))}</div>",
                    unsafe_allow_html=True,
                )

            st.markdown(state.get("diagnostic_rag", ""))

            if struct_out.get("necessite_clarification") and struct_out.get("questions_clarification"):
                st.warning("**Questions de clarification pour le technicien :**")
                for q_clar in struct_out["questions_clarification"]:
                    st.markdown(f"- {q_clar}")

            if struct_out.get("incertitudes"):
                with st.expander("Incertitudes identifiées"):
                    for inc in struct_out["incertitudes"]:
                        st.markdown(f"- {inc}")

            if struct_out.get("citations"):
                with st.expander(f"Citations vérifiables du manuel ({len(struct_out['citations'])})"):
                    for cit in struct_out["citations"]:
                        st.markdown(
                            f"- **Page {cit.get('page')}** : _{cit.get('extrait_pertinent')}_"
                        )

            images = state.get("manual_images", [])
            if images:
                with st.expander(f"Pages et schémas sources ({len(images)})", expanded=False):
                    cols = st.columns(min(len(images), 3))
                    for c, img in zip(cols, images[:3]):
                        if os.path.exists(img["path"]):
                            c.image(
                                img["path"],
                                caption=f"Page {img['page']} — {img['reason']}",
                                use_container_width=True,
                            )

        if col_gmao is not None:
            with col_gmao:
                st.subheader(f"Contexte GMAO ({state.get('equipment_id')})")
                open_tickets = state.get("open_tickets", [])
                st.markdown(f"**Tickets ouverts ({len(open_tickets)})**")
                if open_tickets:
                    for tk in open_tickets:
                        st.warning(f"**{tk['ticket_id']}** — {tk['title']} *({tk['status']})*")
                else:
                    st.info("Aucun ticket ouvert sur cet équipement.")

                history = state.get("equipment_history", [])
                st.markdown(f"**Historique récent ({len(history)})**")
                if history:
                    for item in history:
                        st.markdown(f"- **{item['date']}** · *{item['type']}* : {item['details']}")
                else:
                    st.caption("Aucun historique enregistré.")

        # =============================================================
        # VALIDATION HUMAINE (HITL)
        # =============================================================
        status = state.get("workflow_status")
        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        if status == "en_attente_validation":
            st.divider()
            st.subheader("Approbation humaine requise (HITL)")

            if state.get("doublon_potentiel"):
                st.warning(
                    f"**Alerte doublon potentiel :** {state.get('justification_doublon')}"
                )

            st.info(
                f"Le workflow est suspendu. Relisez ou modifiez le brouillon avant d'autoriser "
                f"l'écriture MCP `create_ticket` au nom de **`{state.get('user_id')}`**."
            )

            tid = st.session_state.thread_id
            edited_title = st.text_input(
                "Titre du ticket :",
                value=state.get("draft_title", ""),
                key=f"edit_title_{tid}",
            )
            edited_desc = st.text_area(
                "Description détaillée :",
                value=state.get("draft_description", ""),
                height=140,
                key=f"edit_desc_{tid}",
            )

            b1, b2, b3 = st.columns([1.3, 1, 1.5])
            btn_approve = b1.button("Approuver et créer", type="primary", use_container_width=True)
            btn_reject = b2.button("Rejeter", use_container_width=True)
            btn_tamper = b3.button("Tester intégrité HMAC", use_container_width=True)

            if btn_approve or btn_tamper:
                token = generer_jeton_approbation(
                    user_id=state.get("user_id", ""),
                    equipment_id=state.get("equipment_id", ""),
                    title=edited_title,
                    description=edited_desc,
                )
                title_to_send = (
                    f"{edited_title} [MODIFIÉ ILLÉGALEMENT]" if btn_tamper else edited_title
                )
                with st.spinner("Validation côté serveur MCP…"):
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
                    maintenance_graph.ainvoke(Command(resume={"approved": False}), config=config)
                )
                st.session_state.current_state = resumed_state
                st.rerun()

        elif status == "ticket_cree":
            st.divider()
            ticket_res = state.get("ticket_result", {})
            if ticket_res.get("idempotent_replay"):
                st.warning(ticket_res.get("message", "Ticket déjà existant (idempotence)."))
            else:
                st.success(ticket_res.get("message", "Ticket créé avec succès."))
            st.json(ticket_res.get("ticket", {}))

            if st.button("Tester l'idempotence (rejouer la même requête MCP)"):
                (replay_res,) = asyncio.run(
                    _call_mcp_batch(
                        [
                            (
                                "create_ticket",
                                {
                                    "equipment_id": state.get("equipment_id"),
                                    "title": state.get("approved_title"),
                                    "description": state.get("approved_description"),
                                    "approval_token": state.get("approval_token"),
                                },
                            )
                        ]
                    )
                )
                st.info(f"Réponse serveur MCP : **{replay_res.get('message')}**")
                st.json(replay_res)

        elif status == "erreur_securite_mcp":
            st.divider()
            ticket_res = state.get("ticket_result", {})
            st.error(
                f"**Blocage sécurité MCP** (`{ticket_res.get('error_code')}`) : "
                f"{ticket_res.get('message')}"
            )

        elif status == "rejete_par_humain":
            st.divider()
            st.warning("Brouillon rejeté par l'opérateur. Aucune écriture effectuée dans la GMAO.")


# =====================================================================
# ONGLET 2 : BENCHMARK RERANKER (L2.5)
# =====================================================================
with tab_metrics:
    st.subheader("Comparatif des configurations de Reranking (L2.5)")
    if os.path.exists(REPORTS_METRICS_PATH):
        with open(REPORTS_METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        base = metrics.get("sans_reranker", {})
        base_ndcg = base.get("nDCG@5", 0.0)
        base_mrr = base.get("MRR@10", 0.0)

        cols = st.columns(3)
        for col, key in zip(cols, ("sans_reranker", "reranker_initial", "reranker_adapte")):
            if key in metrics:
                item = metrics[key]
                delta_ndcg = item["nDCG@5"] - base_ndcg
                delta_txt = (
                    f"{delta_ndcg:+.4f} vs baseline" if key != "sans_reranker" else f"MRR@10 : {base_mrr:.4f}"
                )
                col.metric(
                    label=item["label"],
                    value=f"{item['nDCG@5']:.4f}",
                    delta=delta_txt,
                )

        chart_rows = [
            {
                "Configuration": metrics[k]["label"],
                "nDCG@5": metrics[k]["nDCG@5"],
                "MRR@10": metrics[k]["MRR@10"],
                "Recall@5": metrics[k]["Recall@5"],
            }
            for k in ("sans_reranker", "reranker_initial", "reranker_adapte")
            if k in metrics
        ]
        st.bar_chart(
            pd.DataFrame(chart_rows).set_index("Configuration"),
            use_container_width=True,
        )

        if os.path.exists(REPORTS_MD_PATH):
            with open(REPORTS_MD_PATH, "r", encoding="utf-8") as f:
                st.markdown(f.read())
    else:
        st.info(
            "Aucun rapport trouvé. Exécutez `python prepare_reranker_dataset.py`, "
            "`python finetune_reranker.py` puis `python evaluate_reranker.py`."
        )
