"""Molecular Sequence Intelligence: ChemBERTa/MoLFormer + PEFT LoRA + Masked Token Learning."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

SMILES_VOCAB = list(
    " #()%+-./0123456789:=@ABCEFGHIKLMNOPRSTUVWXYZ[\\]abcdefgilmnoprstuy"
)
PAD_ID = 0
CLS_ID = 1
MASK_ID = 2
UNK_ID = 3
OFFSET = 4


def tokenize_smiles_fallback(smiles_list: list[str], max_len: int = 128) -> dict[str, torch.Tensor]:
    """Deterministic character/atom SMILES tokenizer padded to batch length for fast CPU/GPU execution."""
    char_to_id = {ch: idx + OFFSET for idx, ch in enumerate(SMILES_VOCAB)}
    eff_len = min(max_len, max((len(s) for s in smiles_list), default=1) + 1)
    ids_batch: list[list[int]] = []
    masks_batch: list[list[int]] = []
    for smi in smiles_list:
        tokens = [CLS_ID] + [char_to_id.get(c, UNK_ID) for c in smi[: eff_len - 1]]
        pad_len = eff_len - len(tokens)
        attn = [1] * len(tokens) + [0] * pad_len
        tokens = tokens + [PAD_ID] * pad_len
        ids_batch.append(tokens)
        masks_batch.append(attn)
    return {
        "input_ids": torch.tensor(ids_batch, dtype=torch.long),
        "attention_mask": torch.tensor(masks_batch, dtype=torch.long),
    }


class LightweightSmilesTransformer(nn.Module):
    """Compact Transformer encoder used when HF hub models are offline/disabled."""

    def __init__(self, hidden_dim: int = 128, num_layers: int = 2, nhead: int = 4) -> None:
        super().__init__()
        vocab_size = len(SMILES_VOCAB) + OFFSET + 2
        self.hidden_dim = hidden_dim
        self.embed = nn.Embedding(vocab_size, hidden_dim, padding_idx=PAD_ID)
        self.pos_embed = nn.Embedding(256, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.mlm_head = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.embed(input_ids) + self.pos_embed(pos)
        key_padding_mask = attention_mask == 0
        seq_out = self.encoder(x, src_key_padding_mask=key_padding_mask)
        # Masked mean pool
        mask_f = attention_mask.unsqueeze(-1).float()
        pooled = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        mlm_logits = self.mlm_head(seq_out)
        return pooled, mlm_logits


class SequenceEncoder(nn.Module):
    """Molecular sequence encoder supporting pretrained ChemBERTa/MoLFormer + LoRA or offline fallback."""

    def __init__(
        self,
        out_dim: int = 128,
        hf_model_name: str = "seyonec/ChemBERTa-zinc-base-v1",
        use_pretrained_hf: bool = False,
        use_lora: bool = True,
        freeze_backbone: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.hf_model_name = hf_model_name
        self.backbone_mode = "lightweight_smiles_transformer"
        self.tokenizer: Any = None
        self.hf_model: Any = None
        self.fallback_model: LightweightSmilesTransformer | None = None

        if use_pretrained_hf:
            try:
                from transformers import AutoModel, AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(hf_model_name, local_files_only=False)
                self.hf_model = AutoModel.from_pretrained(hf_model_name, local_files_only=False)
                backbone_dim = int(self.hf_model.config.hidden_size)

                if freeze_backbone:
                    for p in self.hf_model.parameters():
                        p.requires_grad = False

                if use_lora:
                    try:
                        from peft import LoraConfig, get_peft_model

                        lora_cfg = LoraConfig(
                            r=8,
                            lora_alpha=16,
                            target_modules=["query", "value"],
                            lora_dropout=0.1,
                            bias="none",
                        )
                        self.hf_model = get_peft_model(self.hf_model, lora_cfg)
                        self.backbone_mode = "pretrained_hf_lora"
                    except Exception:
                        self.backbone_mode = "pretrained_hf_frozen"
                else:
                    self.backbone_mode = "pretrained_hf_frozen" if freeze_backbone else "pretrained_hf_finetuned"
            except Exception:
                self.hf_model = None
                self.tokenizer = None

        if self.hf_model is None:
            backbone_dim = 128
            self.fallback_model = LightweightSmilesTransformer(hidden_dim=backbone_dim)
            self.backbone_mode = "lightweight_smiles_transformer"

        self.proj = nn.Sequential(
            nn.Linear(backbone_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def encode_smiles(self, smiles_list: list[str], device: torch.device) -> torch.Tensor:
        if self.hf_model is not None and self.tokenizer is not None:
            tokens = self.tokenizer(
                smiles_list,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            tokens = {k: v.to(device) for k, v in tokens.items()}
            outputs = self.hf_model(**tokens)
            hidden = outputs.last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return self.proj(pooled)

        assert self.fallback_model is not None
        tokens = tokenize_smiles_fallback(smiles_list)
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)
        pooled, _ = self.fallback_model(input_ids, attention_mask)
        return self.proj(pooled)

    def compute_mlm_loss(self, smiles_list: list[str], device: torch.device, mask_prob: float = 0.15) -> torch.Tensor:
        """Self-supervised masked molecular token learning objective (on fallback transformer)."""
        if self.fallback_model is None:
            return torch.tensor(0.0, device=device)
        tokens = tokenize_smiles_fallback(smiles_list)
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)
        labels = input_ids.clone()

        rand = torch.rand_like(input_ids.float())
        mask_arr = (rand < mask_prob) & (input_ids >= OFFSET)
        masked_ids = input_ids.clone()
        masked_ids[mask_arr] = MASK_ID
        labels[~mask_arr] = -100

        _, mlm_logits = self.fallback_model(masked_ids, attention_mask)
        loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        return loss_fn(mlm_logits.view(-1, mlm_logits.size(-1)), labels.view(-1))
