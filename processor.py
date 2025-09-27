import io
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import tiktoken
from PIL import Image
import torch
from torchvision import transforms


@dataclass
class ProcessorConfig:
    image_size: int = 224
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    text_context_length: int = 128
    tokenizer_name: str = "gpt2"
    pad_token_id: int = 50256  # GPT-2 EOS as pad
    bos_token_id: int = 50256
    eos_token_id: int = 50256


class VLMProcessor:
    """
    Lightweight processor to normalize images and tokenize text for a VLM.
    Uses tiktoken for tokenization and torchvision for image transforms.
    """

    def __init__(self, config: Optional[ProcessorConfig] = None):
        self.config = config or ProcessorConfig()
        # tiktoken encoders are fast; using GPT-2 BPE as a simple default
        self.tokenizer = tiktoken.get_encoding(self.config.tokenizer_name)
        self.image_transform = transforms.Compose(
            [
                transforms.Resize(self.config.image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(self.config.image_size),
                transforms.ConvertImageDtype(torch.float32),
                transforms.Normalize(mean=self.config.mean, std=self.config.std),
            ]
        )

    def _load_image(self, image: Union[str, bytes, Image.Image]) -> Image.Image:
        if isinstance(image, Image.Image):
            img = image.convert("RGB")
        elif isinstance(image, (str, bytes)):
            if isinstance(image, str):
                img = Image.open(image).convert("RGB")
            else:
                img = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            raise TypeError("Unsupported image input type")
        return img

    def process_image(self, image: Union[str, bytes, Image.Image]) -> torch.Tensor:
        img = self._load_image(image)
        t = transforms.functional.to_tensor(img)
        t = self.image_transform(t)  # CxHxW normalized float
        return t

    def tokenize(self, text: Union[str, List[str]], add_bos: bool = True, add_eos: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        is_batch = isinstance(text, list)
        texts = text if is_batch else [text]
        input_ids: List[List[int]] = []
        for t in texts:
            ids = self.tokenizer.encode(t)
            if add_bos:
                ids = [self.config.bos_token_id] + ids
            if add_eos:
                ids = ids + [self.config.eos_token_id]
            ids = ids[: self.config.text_context_length]
            input_ids.append(ids)

        max_len = max(len(x) for x in input_ids) if input_ids else 0
        max_len = min(max_len, self.config.text_context_length)
        padded: List[List[int]] = []
        attn_mask: List[List[int]] = []
        for ids in input_ids:
            pad_len = max_len - len(ids)
            padded.append(ids + [self.config.pad_token_id] * pad_len)
            attn_mask.append([1] * len(ids) + [0] * pad_len)

        tokens = torch.tensor(padded, dtype=torch.long)
        mask = torch.tensor(attn_mask, dtype=torch.long)
        return (tokens, mask) if is_batch else (tokens[0], mask[0])

    def process(
        self,
        image: Optional[Union[str, bytes, Image.Image]] = None,
        text: Optional[Union[str, List[str]]] = None,
    ) -> dict:
        out: dict = {}
        if image is not None:
            out["pixel_values"] = self.process_image(image)
        if text is not None:
            tokens, mask = self.tokenize(text)
            out["input_ids"] = tokens
            out["attention_mask"] = mask
        return out


