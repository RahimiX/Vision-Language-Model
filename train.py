from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader


@dataclass
class TrainConfig:
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.98)
    num_epochs: int = 3
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    mixed_precision: bool = True
    log_every: int = 50


def shift_right(input_ids: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    # Shift targets for decoder teacher forcing
    bos = torch.full((input_ids.size(0), 1), pad_token_id, dtype=input_ids.dtype, device=input_ids.device)
    return torch.cat([bos, input_ids[:, :-1]], dim=1)


def compute_ce_loss(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
    vocab = logits.size(-1)
    return nn.functional.cross_entropy(
        logits.reshape(-1, vocab), labels.reshape(-1), ignore_index=ignore_index
    )


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler],
    device: torch.device,
    cfg: TrainConfig,
    pad_token_id: int,
) -> Dict[str, Any]:
    model.train()
    total_loss = 0.0
    step = 0

    for batch_idx, batch in enumerate(dataloader):
        pixel_values = batch.get("pixel_values")
        input_ids = batch["input_ids"]  # (B, T)
        attention_mask = batch.get("attention_mask")

        if pixel_values is not None:
            pixel_values = pixel_values.to(device)
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        decoder_input_ids = shift_right(input_ids, pad_token_id)

        with autocast(enabled=cfg.mixed_precision):
            logits = model(
                decoder_input_ids=decoder_input_ids,
                pixel_values=pixel_values,
                tgt_key_padding_mask=(attention_mask == 0) if attention_mask is not None else None,
            )
            loss = compute_ce_loss(logits, input_ids, ignore_index=pad_token_id)

        loss = loss / cfg.grad_accum_steps
        if scaler is not None and cfg.mixed_precision:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (batch_idx + 1) % cfg.grad_accum_steps == 0:
            if scaler is not None and cfg.mixed_precision:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            if scaler is not None and cfg.mixed_precision:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

        total_loss += loss.item() * cfg.grad_accum_steps

        if step > 0 and step % cfg.log_every == 0:
            print(f"step {step} | loss {total_loss / (step):.4f}")

    return {"train_loss": total_loss / max(step, 1)}


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    cfg: Optional[TrainConfig] = None,
    pad_token_id: int = 0,
) -> Dict[str, Any]:
    cfg = cfg or TrainConfig()
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas)
    scaler = GradScaler(enabled=cfg.mixed_precision)

    history = {}
    for epoch in range(cfg.num_epochs):
        print(f"Epoch {epoch+1}/{cfg.num_epochs}")
        metrics = train_one_epoch(model, train_loader, optimizer, scaler, device, cfg, pad_token_id)
        history[f"epoch_{epoch+1}"] = metrics
    return history


