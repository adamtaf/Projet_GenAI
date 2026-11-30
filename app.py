import os
import time
import uuid
import streamlit as st
from rag_agent import YanmarMultimodalAgent

UPLOAD_DIR = "./temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(
    page_title="RAG Multimodal Yanmar 6LY3",
    page_icon="⚓",
    layout="wide",
)

st.title("⚓ Assistant RAG Multimodal — Yanmar 6LY3")
st.caption("Recherche hybride rapide (LlamaIndex + BM25), recherche visuelle CLIP et rapports d'incident (.txt).")


@st.cache_resource(show_spinner="Chargement de l'index et de bge-m3 (float16)...")
def load_agent() -> YanmarMultimodalAgent:
    return YanmarMultimodalAgent()


try:
    agent = load_agent()
except Exception as e:
    st.error(
        f"Erreur au chargement de l'index : {e}\n\n"
        "Vérifie qu'Ollama est démarré et que l'index ChromaDB existe."
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0


def save_uploaded_file(uploaded_file) -> str:
    ext = os.path.splitext(uploaded_file.name)[1]
    unique_name = f"{uuid.uuid4().hex}{ext}"
    dest_path = os.path.join(UPLOAD_DIR, unique_name)
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest_path


with st.sidebar:
    st.header("Paramètres")
    selected_model = st.selectbox(
        "Modèle Ollama",
        options=["qwen2.5:7b", "qwen2.5:3b"],
        index=0,
        help="qwen2.5:3b est ~2.5x plus rapide sur MacBook (nécessite `ollama pull qwen2.5:3b`).",
    )
    if st.button("🔄 Nouvelle conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.uploader_key += 1
        st.rerun()

    show_steps = st.checkbox("Afficher les étapes de recherche", value=True)
    max_images = st.slider("Nombre max de pages affichées", min_value=1, max_value=6, value=3)

# Zone de pièces jointes multimodales
with st.expander("📎 Joindre une image (CLIP) ou un rapport d'incident (.txt)", expanded=False):
    col_up1, col_up2 = st.columns(2)
    with col_up1:
        uploaded_image = st.file_uploader(
            "Image / Schéma / Photo pièce (CLIP)",
            type=["png", "jpg", "jpeg", "webp"],
            key=f"img_up_{st.session_state.uploader_key}",
        )
        if uploaded_image:
            st.image(uploaded_image, caption=uploaded_image.name, width=220)

    with col_up2:
        uploaded_txt = st.file_uploader(
            "Rapport d'incident (.txt)",
            type=["txt"],
            key=f"txt_up_{st.session_state.uploader_key}",
        )
        if uploaded_txt:
            preview_txt = uploaded_txt.getvalue().decode("utf-8", errors="replace")
            st.text_area("Aperçu du rapport", preview_txt[:500], height=120, disabled=True)

    analyze_attachments_only = st.button(
        "🔍 Analyser uniquement les fichiers joints",
        disabled=(uploaded_image is None and uploaded_txt is None),
    )

# Affichage de l'historique
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg.get("attached_image") and os.path.exists(msg["attached_image"]):
            st.image(msg["attached_image"], caption="Image jointe à la requête", width=240)

        if msg.get("attached_txt_name"):
            st.info(f"📄 Rapport d'incident joint : `{msg['attached_txt_name']}`")

        if msg.get("steps") and show_steps:
            with st.expander("Étapes de recherche"):
                for step in msg["steps"]:
                    st.write(f"**Étape {step['step']}** — `{step['tool']}` : `{step['args']}`")

        if msg.get("images"):
            with st.expander(f"Pages / schémas sources du manuel ({len(msg['images'])})", expanded=True):
                cols = st.columns(min(len(msg["images"]), max_images))
                for col, img in zip(cols, msg["images"][:max_images]):
                    if os.path.exists(img["path"]):
                        col.image(
                            img["path"],
                            caption=f"Page {img['page']} — {img['reason']}",
                            use_container_width=True,
                        )

chat_prompt = st.chat_input("Pose ta question technique (ex: Je veux une vue extérieure du moteur)")

user_query = None
if chat_prompt:
    user_query = chat_prompt
elif analyze_attachments_only:
    user_query = "Analyse les fichiers joints (image et/ou rapport d'incident) et donne le diagnostic technique complet d'après le manuel Yanmar 6LY3."

if user_query:
    saved_img_path = save_uploaded_file(uploaded_image) if uploaded_image else None
    saved_txt_path = save_uploaded_file(uploaded_txt) if uploaded_txt else None
    txt_display_name = uploaded_txt.name if uploaded_txt else None

    with st.chat_message("user"):
        st.markdown(user_query)
        if saved_img_path:
            st.image(saved_img_path, caption=uploaded_image.name, width=240)
        if txt_display_name:
            st.info(f"📄 Rapport d'incident joint : `{txt_display_name}`")

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query,
            "attached_image": saved_img_path,
            "attached_txt_name": txt_display_name,
        }
    )

    with st.chat_message("assistant"):
        t0 = time.perf_counter()
        with st.spinner("Recherche dans le manuel..."):
            prep = agent.prepare_context(
                question=user_query,
                query_image_path=saved_img_path,
                incident_txt_path=saved_txt_path,
            )

        # Streaming de la réponse en temps réel
        full_answer = st.write_stream(
            agent.stream_answer(
                full_prompt=prep["full_prompt"],
                chat_history=st.session_state.messages[:-1],
                model_name=selected_model,
            )
        )
        elapsed = round(time.perf_counter() - t0, 1)
        st.caption(f"⏱️ Répondu en {elapsed} s avec `{selected_model}`")

        if prep["steps"] and show_steps:
            with st.expander("Étapes de recherche"):
                for step in prep["steps"]:
                    st.write(f"**Étape {step['step']}** — `{step['tool']}` : `{step['args']}`")

        if prep["images"]:
            with st.expander(f"Pages / schémas sources du manuel ({len(prep['images'])})", expanded=True):
                cols = st.columns(min(len(prep["images"]), max_images))
                for col, img in zip(cols, prep["images"][:max_images]):
                    if os.path.exists(img["path"]):
                        col.image(
                            img["path"],
                            caption=f"Page {img['page']} — {img['reason']}",
                            use_container_width=True,
                        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_answer,
            "images": prep["images"],
            "steps": prep["steps"],
        }
    )

    if saved_img_path or saved_txt_path:
        st.session_state.uploader_key += 1
        st.rerun()