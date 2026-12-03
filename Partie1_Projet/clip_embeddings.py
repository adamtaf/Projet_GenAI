import torch
from PIL import Image
from pydantic import PrivateAttr
from transformers import CLIPModel, CLIPProcessor
from llama_index.core.embeddings import MultiModalEmbedding
from llama_index.core.schema import ImageType


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class TransformersCLIPEmbedding(MultiModalEmbedding):
    """Embedding multimodal CLIP intégré à LlamaIndex (texte <-> image et image <-> image)."""

    model_name: str = "openai/clip-vit-base-patch32"

    _device: str = PrivateAttr()
    _model: CLIPModel = PrivateAttr()
    _processor: CLIPProcessor = PrivateAttr()

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", **kwargs):
        super().__init__(model_name=model_name, **kwargs)
        self._device = get_device()
        self._processor = CLIPProcessor.from_pretrained(model_name)
        self._model = CLIPModel.from_pretrained(model_name).to(self._device)
        self._model.eval()

    @staticmethod
    def _extract_tensor(features) -> torch.Tensor:
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        return features / features.norm(p=2, dim=-1, keepdim=True)

    def _get_text_embedding(self, text: str) -> list[float]:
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