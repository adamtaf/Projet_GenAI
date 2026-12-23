import torch
from huggingface_hub import try_to_load_from_cache
from PIL import Image
from pydantic import PrivateAttr
from transformers import CLIPModel, CLIPProcessor
from llama_index.core.embeddings import MultiModalEmbedding
from llama_index.core.schema import ImageType

DEFAULT_CLIP_IMAGE_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_MULTILINGUAL_CLIP_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"


def get_device() -> str:
    """Sélectionne Apple Silicon MPS en priorité sur Mac, puis CUDA, sinon CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _is_cached(repo_id: str) -> bool:
    for fname in ("config.json", "model.safetensors", "pytorch_model.bin", "modules.json"):
        if isinstance(try_to_load_from_cache(repo_id, fname), str):
            return True
    return False


class TransformersCLIPEmbedding(MultiModalEmbedding):
    """
    Embedding multimodal CLIP intégré à LlamaIndex sur MPS/CUDA/CPU.
    - Chargement rapide depuis le cache local (sans attentes/retries réseau).
    - Encodage image : openai/clip-vit-base-patch32 (512 dims)
    - Encodage texte multilingue (FR/EN -> espace CLIP) :
      sentence-transformers/clip-ViT-B-32-multilingual-v1 si en cache local,
      sinon repli immédiat sur l'encodeur texte CLIP standard.
    """

    model_name: str = DEFAULT_CLIP_IMAGE_MODEL
    multilingual_text_model: str = DEFAULT_MULTILINGUAL_CLIP_TEXT_MODEL
    use_multilingual_text: bool = True

    _device: str = PrivateAttr()
    _model: CLIPModel = PrivateAttr()
    _processor: CLIPProcessor = PrivateAttr()
    _st_text_model: object | None = PrivateAttr(default=None)
    _active_text_backend: str = PrivateAttr(default="clip_standard")

    def __init__(
        self,
        model_name: str = DEFAULT_CLIP_IMAGE_MODEL,
        multilingual_text_model: str = DEFAULT_MULTILINGUAL_CLIP_TEXT_MODEL,
        use_multilingual_text: bool = True,
        **kwargs,
    ):
        super().__init__(
            model_name=model_name,
            multilingual_text_model=multilingual_text_model,
            use_multilingual_text=use_multilingual_text,
            **kwargs,
        )
        self._device = get_device()
        local_only = _is_cached(model_name)
        self._processor = CLIPProcessor.from_pretrained(model_name, local_files_only=local_only)
        self._model = CLIPModel.from_pretrained(model_name, local_files_only=local_only).to(
            self._device
        )
        self._model.eval()

        self._st_text_model = None
        self._active_text_backend = f"clip:{model_name}"

        # Ne charge le modèle texte multilingue que s'il est déjà en cache local
        # afin d'éviter un blocage réseau de 30s+ pendant une requête utilisateur.
        if use_multilingual_text and multilingual_text_model and _is_cached(multilingual_text_model):
            try:
                from sentence_transformers import SentenceTransformer

                self._st_text_model = SentenceTransformer(
                    multilingual_text_model,
                    device=self._device,
                    local_files_only=True,
                )
                self._active_text_backend = f"multilingual_clip:{multilingual_text_model}"
            except Exception:
                self._st_text_model = None

    @property
    def active_text_backend(self) -> str:
        return self._active_text_backend

    @staticmethod
    def _extract_tensor(features) -> torch.Tensor:
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        return features / features.norm(p=2, dim=-1, keepdim=True)

    def _get_text_embedding(self, text: str) -> list[float]:
        if self._st_text_model is not None:
            vec = self._st_text_model.encode(
                text,
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
            return vec.detach().cpu().tolist()

        inputs = self._processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(self._device)
        with torch.no_grad():
            features = self._model.get_text_features(**inputs)
            features = self._extract_tensor(features)
        return features[0].cpu().tolist()

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)

    def _get_image_embedding(self, img_file_path: ImageType) -> list[float]:
        if isinstance(img_file_path, Image.Image):
            image = img_file_path.convert("RGB")
        else:
            image = Image.open(img_file_path).convert("RGB")

        inputs = self._processor(images=image, return_tensors="pt").to(self._device)
        with torch.no_grad():
            features = self._model.get_image_features(**inputs)
            features = self._extract_tensor(features)
        return features[0].cpu().tolist()

    async def _aget_image_embedding(self, img_file_path: ImageType) -> list[float]:
        return self._get_image_embedding(img_file_path)
