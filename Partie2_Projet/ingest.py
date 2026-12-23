import os
import re
import pymupdf
import chromadb
from tqdm import tqdm

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import ImageNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.readers.file import PyMuPDFReader
from llama_index.vector_stores.chroma import ChromaVectorStore

from clip_embeddings import TransformersCLIPEmbedding, get_device

# --- Configuration ---
PDF_PATH = "./YANMAR-WORKSHOP-MANUAL-6LY3-ETP-STP-UTP.pdf"
IMAGES_DIR = "./extracted_data"
FIGURES_DIR = "./extracted_figures"
CHROMA_PATH = "./chroma_db"

TEXT_COLLECTION_NAME = "yanmar_text_v3"
IMAGE_COLLECTION_NAME = "yanmar_clip_images_v3"
FIGURE_COLLECTION_NAME = "yanmar_clip_figures_v2"

TEXT_EMBED_MODEL = "BAAI/bge-m3"
CLIP_EMBED_MODEL = "openai/clip-vit-base-patch32"

CHUNK_SIZE = 512
CHUNK_OVERLAP = 80


def render_pdf_pages_as_images(pdf_path: str, images_dir: str) -> int:
    """Génère le rendu PNG de chaque page du PDF si absent."""
    os.makedirs(images_dir, exist_ok=True)
    pdf_doc = pymupdf.open(pdf_path)
    total_pages = len(pdf_doc)

    for page_idx in range(total_pages):
        img_path = os.path.join(images_dir, f"page_{page_idx + 1}.png")
        if not os.path.exists(img_path):
            pix = pdf_doc[page_idx].get_pixmap(dpi=150)
            pix.save(img_path)

    pdf_doc.close()
    return total_pages


def extract_embedded_figures(
    pdf_path: str,
    figures_dir: str = FIGURES_DIR,
    min_width: int = 120,
    min_height: int = 120,
) -> list[dict]:
    """Extrait les figures et schémas intégrés du PDF (Étape 2 — L2.2)."""
    os.makedirs(figures_dir, exist_ok=True)
    pdf_doc = pymupdf.open(pdf_path)
    seen_xrefs: set[int] = set()
    extracted: list[dict] = []

    for page_idx in range(len(pdf_doc)):
        page_num = page_idx + 1
        for fig_idx, img_info in enumerate(pdf_doc[page_idx].get_images(full=True), start=1):
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            base = pdf_doc.extract_image(xref)
            width = base.get("width", 0)
            height = base.get("height", 0)
            if width < min_width or height < min_height:
                continue
            seen_xrefs.add(xref)
            ext = base.get("ext", "png")
            out_path = os.path.join(figures_dir, f"fig_p{page_num}_{fig_idx}.{ext}")
            if not os.path.exists(out_path):
                with open(out_path, "wb") as f:
                    f.write(base["image"])
            extracted.append(
                {
                    "page_label": str(page_num),
                    "file_name": os.path.basename(pdf_path),
                    "image_path": out_path,
                    "modality": "figure",
                    "width": width,
                    "height": height,
                }
            )

    pdf_doc.close()
    return extracted


def extract_with_llamaindex(pdf_path: str, images_dir: str):
    """Extrait le texte et les images sous forme de Documents / ImageDocuments LlamaIndex."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF introuvable : {pdf_path}")

    print("1/4 - Rendu des pages du PDF en images PNG...")
    total_pages = render_pdf_pages_as_images(pdf_path, images_dir)
    print(f"    -> {total_pages} pages disponibles dans {images_dir}")

    print("2/4 - Extraction du texte du PDF via LlamaIndex (PyMuPDFReader)...")
    pdf_reader = PyMuPDFReader()
    raw_text_docs = pdf_reader.load_data(file_path=pdf_path)

    file_name = os.path.basename(pdf_path)
    text_documents = []
    for idx, doc in enumerate(raw_text_docs, start=1):
        if not doc.text or not doc.text.strip():
            continue
        page_num = str(doc.metadata.get("source", idx))
        page_img_path = os.path.join(images_dir, f"page_{page_num}.png")

        doc.metadata.update(
            {
                "page_label": page_num,
                "file_name": file_name,
                "image_path": page_img_path,
                "modality": "text",
            }
        )
        doc.excluded_embed_metadata_keys = ["image_path", "file_name", "modality", "file_path", "source"]
        doc.excluded_llm_metadata_keys = ["image_path", "file_name", "modality", "file_path", "source"]
        text_documents.append(doc)

    print(f"    -> {len(text_documents)} pages texte extraites.")

    print("3/4 - Chargement des images via LlamaIndex (SimpleDirectoryReader -> ImageDocument)...")
    image_reader = SimpleDirectoryReader(input_dir=images_dir, required_exts=[".png"])
    image_documents = image_reader.load_data()

    for img_doc in image_documents:
        img_path = img_doc.image_path or img_doc.metadata.get("file_path", "")
        basename = os.path.basename(img_path)
        match = re.search(r"page_(\d+)\.png", basename)
        page_num = match.group(1) if match else "?"

        img_doc.metadata.update(
            {
                "page_label": page_num,
                "file_name": file_name,
                "image_path": img_path,
                "modality": "image",
            }
        )

    print(f"    -> {len(image_documents)} ImageDocuments créés.")
    return text_documents, image_documents


def build_multimodal_index(text_documents, image_documents) -> None:
    """Indexe les chunks texte (bge-m3) et les ImageNodes (CLIP) dans ChromaDB."""
    device = get_device()
    print(f"4/4 - Chargement des modèles d'embedding sur {device} (bge-m3 + CLIP)...")

    text_embed_model = HuggingFaceEmbedding(model_name=TEXT_EMBED_MODEL, device=device)
    clip_embed_model = TransformersCLIPEmbedding(model_name=CLIP_EMBED_MODEL)

    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    for col_name in (TEXT_COLLECTION_NAME, IMAGE_COLLECTION_NAME):
        try:
            chroma_client.delete_collection(col_name)
        except Exception:
            pass

    text_collection = chroma_client.create_collection(TEXT_COLLECTION_NAME)
    image_collection = chroma_client.create_collection(IMAGE_COLLECTION_NAME)

    text_vector_store = ChromaVectorStore(chroma_collection=text_collection)
    image_vector_store = ChromaVectorStore(chroma_collection=image_collection)

    # 1. Découpage et indexation des chunks texte via LlamaIndex
    print("    -> Découpage et indexation du texte (bge-m3)...")
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    text_nodes = splitter.get_nodes_from_documents(text_documents)

    VectorStoreIndex(
        nodes=text_nodes,
        storage_context=StorageContext.from_defaults(vector_store=text_vector_store),
        embed_model=text_embed_model,
        show_progress=True,
    )

    # 2. Encodage CLIP et insertion directe des ImageNodes dans ChromaDB
    print("    -> Encodage et indexation des images (CLIP)...")
    image_nodes = []
    for img_doc in tqdm(image_documents, desc="Embeddings CLIP"):
        img_path = img_doc.image_path or img_doc.metadata.get("image_path")
        node = ImageNode(
            image_path=img_path,
            metadata=img_doc.metadata,
        )
        node.embedding = clip_embed_model.get_image_embedding(img_path)
        image_nodes.append(node)

    image_vector_store.add(image_nodes)

    # 3. Extraction et indexation des figures/schémas intégrés (Étape 2)
    figures = extract_embedded_figures(PDF_PATH, FIGURES_DIR)
    if figures:
        try:
            chroma_client.delete_collection(FIGURE_COLLECTION_NAME)
        except Exception:
            pass
        figure_collection = chroma_client.create_collection(FIGURE_COLLECTION_NAME)
        figure_vector_store = ChromaVectorStore(chroma_collection=figure_collection)
        figure_nodes = []
        for fig in tqdm(figures, desc="Embeddings CLIP figures"):
            node = ImageNode(image_path=fig["image_path"], metadata=fig)
            node.embedding = clip_embed_model.get_image_embedding(fig["image_path"])
            figure_nodes.append(node)
        figure_vector_store.add(figure_nodes)
        print(f"- Figures/schémas extraits et indexés : {figure_collection.count()}")

    print(
        f"\nIndexation multimodale terminée !\n"
        f"- Chunks texte indexés : {text_collection.count()}\n"
        f"- Pages images indexées via CLIP : {image_collection.count()}"
    )


if __name__ == "__main__":
    text_docs, img_docs = extract_with_llamaindex(PDF_PATH, IMAGES_DIR)
    build_multimodal_index(text_docs, img_docs)