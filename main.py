import argparse
import os
from typing import Dict, Any

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

from processor import VLMProcessor, ProcessorConfig
from vlm import SimpleVLM
from train import fit, TrainConfig


class CaptioningDataset(Dataset):
    def __init__(self, hf_split, processor: VLMProcessor, use_image: bool = True, text_field: str = "caption"):
        self.hf_split = hf_split
        self.processor = processor
        self.use_image = use_image
        self.text_field = text_field

    def __len__(self):
        return len(self.hf_split)

    def __getitem__(self, idx):
        item = self.hf_split[idx]
        text = item[self.text_field]
        proc = self.processor.process(text=text)
        # keep raw for HF pretrained path
        proc["raw_text"] = text
        if self.use_image:
            image = item["image"]
            proc_img = self.processor.process(image=image)
            proc["pixel_values"] = proc_img["pixel_values"]
            proc["raw_image"] = image
        return proc


def collate_fn(batch):
    out: Dict[str, Any] = {}
    # stack images if present
    if "pixel_values" in batch[0]:
        out["pixel_values"] = torch.stack([b["pixel_values"] for b in batch], dim=0)
    # pad tokens already padded to same length by processor if single text per item
    out["input_ids"] = torch.stack([b["input_ids"] for b in batch], dim=0)
    out["attention_mask"] = torch.stack([b["attention_mask"] for b in batch], dim=0)
    return out


def build_scratch_model(processor: VLMProcessor, image_size: int = 224) -> SimpleVLM:
    # use full tokenizer vocab to avoid OOV id errors
    vocab_size = processor.tokenizer.n_vocab
    model = SimpleVLM(
        vocab_size=vocab_size,
        image_size=image_size,
        patch_size=16,
        embed_dim=384,
        enc_layers=6,
        dec_layers=6,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["scratch", "pretrained"], default="scratch")
    # choose a small, accessible image-caption dataset
    parser.add_argument("--dataset", default="lambdalabs/pokemon-blip-captions")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--text_context", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--hf_model", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prepare processor
    processor_cfg = ProcessorConfig(text_context_length=args.text_context, image_size=args.image_size)
    processor = VLMProcessor(processor_cfg)

    # Dataset: use a small captioning dataset suitable for Colab (Flickr8k subset)
    ds = load_dataset(args.dataset)
    # Some datasets have multiple captions per image; choose appropriate text field
    if "caption" not in ds["train"].features and "text" in ds["train"].features:
        caption_field = "text"
    else:
        caption_field = "caption"

    train_ds = CaptioningDataset(ds["train"], processor, use_image=True, text_field=caption_field)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn)

    if args.mode == "scratch":
        model = build_scratch_model(processor, image_size=args.image_size)
        train_cfg = TrainConfig(num_epochs=args.epochs, lr=args.lr)
        fit(model, train_loader, device, cfg=train_cfg, pad_token_id=processor.config.pad_token_id)
    else:
        # Pretrained path: use BLIP base for manageable Colab runs
        from transformers import AutoProcessor, BlipForConditionalGeneration

        hf_model_name = args.hf_model or "Salesforce/blip-image-captioning-base"
        hf_processor = AutoProcessor.from_pretrained(hf_model_name)
        hf_model = BlipForConditionalGeneration.from_pretrained(hf_model_name).to(device)

        # Adapt dataloader for HF processor using raw inputs
        def hf_collate(batch):
            images = [b["raw_image"] for b in batch]
            captions = [b["raw_text"] for b in batch]
            inputs = hf_processor(images=images, text=captions, return_tensors="pt", padding=True)
            return inputs

        train_loader_hf = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=hf_collate
        )

        optimizer = torch.optim.AdamW(hf_model.parameters(), lr=args.lr)
        hf_model.train()
        for epoch in range(args.epochs):
            for step, batch in enumerate(train_loader_hf):
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = hf_model(**batch)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if step % 50 == 0:
                    print(f"epoch {epoch+1} step {step} loss {loss.item():.4f}")


if __name__ == "__main__":
    main()


