| Couche              | Technologie / Modèle                 | Rôle dans le projet                                                            |
| :------------------ | :----------------------------------- | :----------------------------------------------------------------------------- |
| Extraction PDF      | PyMuPDF + PyMuPDFReader              | Extraction texte par page et rendu PNG haute définition (150 DPI)              |
| Chunking            | SentenceSplitter (LlamaIndex)        | Découpage en segments de 512 tokens (chevauchement de 80 tokens)               |
| Embeddings Texte    | BAAI/bge-m3 (float16 sur mps)        | Représentation vectorielle multilingue FR/EN (1024 dimensions)                 |
| Embeddings Visuels  | openai/clip-vit-base-patch32         | Recherche visuelle image-à-image entre une photo jointe et les pages           |
| Base Vectorielle    | ChromaDB (PersistentClient)          | Stockage local séparé des collections texte et images                          |
| Recherche Hybride   | Vecteurs LlamaIndex + BM25 + RRF     | Combinaison de la similarité sémantique et des mots-clés/codes DTC exacts      |
| Orchestration & LLM | LangChain + Ollama (qwen2.5:7b / 3b) | Gestion de l'historique, prompt métier et génération en streaming local        |
| Interface Web       | Streamlit                            | Upload multimodal (.png/.jpg + .txt), streaming et affichage des pages sources |
