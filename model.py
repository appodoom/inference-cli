from typing import *
from pathlib import *
import torch
import torch.nn as nn
import math

# For config loading
def load_json(path: Union[str, Path]) -> Dict[str, Any]:
    import json
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _normalize_vocab(vocab_list: List[str]) -> Dict[str, int]:
    token_to_id = {tok: i for i, tok in enumerate(vocab_list)}

    if len(token_to_id) != len(vocab_list):
        raise ValueError("vocab_list has duplicate tokens")

    return token_to_id


def _build_id_to_token(token_to_id: Dict[str, int]) -> list:
    vocab_size = len(token_to_id)
    id_to_token = ["<UNK>"] * vocab_size
    for tok, idx in token_to_id.items():
        if 0 <= idx < vocab_size:
            id_to_token[idx] = tok
    return id_to_token


def _parse_subd(token: str) -> Optional[int]:
    if token.startswith("SUBD_"):
        try:
            return int(token.split("_", 1)[1])
        except Exception:
            return None
    return None


def build_token_metadata_buffers(token_to_id: Dict[str, int]):
    """
    Types:
      0 = DELIM  (<SOC>, <EOC>, <SOB>, <EOB> and generally <...>)
      1 = SUBD   (SUBD_4, SUBD8, etc.)
      2 = HIT    (HIT_*)
      3 = OTHER
    """
    vocab_size = len(token_to_id)
    id_to_token = _build_id_to_token(token_to_id)

    TYPE_DELIM = 0
    TYPE_SUBD = 1
    TYPE_HIT = 2
    TYPE_OTHER = 3
    n_types = 4

    token_type_ids = torch.full((vocab_size,), TYPE_OTHER, dtype=torch.long)
    is_hit = torch.zeros((vocab_size,), dtype=torch.bool)
    is_sob = torch.zeros((vocab_size,), dtype=torch.bool)

    max_subd = 1

    for idx, tok in enumerate(id_to_token):
        if tok == "<SOB>":
            is_sob[idx] = True

        if tok in {"<SOC>", "<EOC>", "<SOB>", "<EOB>"} or (
            tok.startswith("<") and tok.endswith(">")
        ):
            token_type_ids[idx] = TYPE_DELIM
            continue

        subd = _parse_subd(tok)
        if subd is not None:
            token_type_ids[idx] = TYPE_SUBD
            if subd > max_subd:
                max_subd = subd
            continue

        if tok.startswith("HIT_"):
            token_type_ids[idx] = TYPE_HIT
            is_hit[idx] = True
            continue

        token_type_ids[idx] = TYPE_OTHER

    max_beat_positions = max(1, int(max_subd))

    return {
        "n_types": n_types,
        "TYPE_SUBD": TYPE_SUBD,
        "token_type_ids": token_type_ids,
        "is_hit": is_hit,
        "is_sob": is_sob,
        "max_beat_positions": max_beat_positions,
    }


def build_sinusoidal_table(max_len: int, dim: int) -> torch.Tensor:
    """
    Returns [max_len, dim] fixed sinusoidal positional encodings (on CPU).
    When you .to(device) the model, this buffer follows automatically.
    """
    pe = torch.zeros(max_len, dim, dtype=torch.float32)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(
        1
    )  # [max_len, 1]
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )

    pe[:, 0::2] = torch.sin(position * div_term)
    if dim % 2 == 0:
        pe[:, 1::2] = torch.cos(position * div_term)
    else:
        pe[:, 1::2] = torch.cos(div_term[: (dim // 2)] * position)
    return pe


def make_activation(name: str) -> nn.Module:
    name = name.lower().strip()
    if name in ("gelu",):
        return nn.GELU()
    if name in ("relu",):
        return nn.ReLU()
    if name in ("silu", "swish"):
        return nn.SiLU()
    if name in ("tanh",):
        return nn.Tanh()
    if name in ("leaky_relu", "lrelu"):
        return nn.LeakyReLU(negative_slope=0.1)

    raise ValueError(f"Unknown activation: {name}")


class Transformer_Attention_Block(nn.Module):
    def __init__(
        self,
        number_embeddings: int,
        number_heads: int,
        mlp_ratio: int,
        dropout: float,
        activation_name: str = "gelu",
    ):
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(number_embeddings)
        self.attention_layer = nn.MultiheadAttention(
            embed_dim=number_embeddings,
            num_heads=number_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.layer_norm_2 = nn.LayerNorm(number_embeddings)

        hidden = mlp_ratio * number_embeddings
        if number_embeddings % number_heads != 0:
            raise ValueError("number_embeddings must be divisible by number_heads")
        self.multi_layer_perceptron = nn.Sequential(
            nn.Linear(number_embeddings, hidden),
            make_activation(activation_name),
            nn.Linear(hidden, number_embeddings),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pre_attention = self.layer_norm_1(x)
        attn_out, _ = self.attention_layer(
            pre_attention,
            pre_attention,
            pre_attention,
            attn_mask=attention_mask,
            need_weights=False,
        )
        x = x + self.dropout(
            attn_out
        )  # adding the attention output back to the original input

        pre_mlp = self.layer_norm_2(x)
        x = x + self.multi_layer_perceptron(pre_mlp)
        return x


class GPT(nn.Module):
    def __init__(
        self,
        vocab: List[str],
        context_size: int,
        number_of_layers: int,
        number_of_heads: int,
        number_of_embeddings: int,
        mlp_ratio: int,
        dropout: float,
        tie_weights: bool = True,
        use_type_embeddings: bool = True,
        concat_type_embeddings: bool = False,
        activation_name: str = "gelu",
    ):
        super().__init__()

        token_to_id = _normalize_vocab(vocab)
        self.vocab_size = len(token_to_id)
        self.context_size = context_size
        self.use_type_embeddings = bool(use_type_embeddings)
        self.concat_type_embeddings = bool(concat_type_embeddings) and self.use_type_embeddings
        meta = build_token_metadata_buffers(token_to_id)
        self.n_types = meta["n_types"]
        self.max_beat_positions = meta["max_beat_positions"]
        self.TYPE_SUBD = meta["TYPE_SUBD"]
        self.register_buffer("token_type_ids", meta["token_type_ids"], persistent=True)
        self.register_buffer("is_hit_vocab", meta["is_hit"], persistent=True)
        self.register_buffer("is_sob_vocab", meta["is_sob"], persistent=True)

        self.token_embeddings = nn.Embedding(self.vocab_size, number_of_embeddings)

        if self.use_type_embeddings:
            self.type_embeddings = nn.Embedding(self.n_types, number_of_embeddings)
            if self.concat_type_embeddings:
                self.type_concat_projection = nn.Linear(
                    2 * number_of_embeddings,
                    number_of_embeddings,
                )
            else:
                self.type_concat_projection = None
        else:
            self.type_embeddings = None
            self.type_concat_projection = None

        self.beat_positional_embeddings = nn.Embedding(
            self.max_beat_positions, number_of_embeddings
        )
        self.id_soc = token_to_id.get("<SOC>", None)
        self.id_eoc = token_to_id.get("<EOC>", None)
        self.max_beats_per_cycle = context_size
        self.beat_idx_embeddings = nn.Embedding(
            self.max_beats_per_cycle, number_of_embeddings
        )

        fixed_pe = build_sinusoidal_table(context_size, number_of_embeddings)
        self.register_buffer("fixed_sinusoidal_pe", fixed_pe, persistent=True)

        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                Transformer_Attention_Block(
                    number_embeddings=number_of_embeddings,
                    number_heads=number_of_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    activation_name=activation_name,
                )
                for _ in range(number_of_layers)
            ]
        )

        self.layer_normalization = nn.LayerNorm(number_of_embeddings)
        self.head = nn.Linear(number_of_embeddings, self.vocab_size, bias=False)
        if tie_weights:
            self.head.weight = self.token_embeddings.weight

        mask = torch.triu(
            torch.ones(context_size, context_size, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("causal_mask", mask, persistent=False)

    def _compute_rhythm_ids(
        self,
        batch_of_token_ids: torch.Tensor,
        type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = batch_of_token_ids.shape
        device = batch_of_token_ids.device

        if type_ids is None:
            type_ids = self.token_type_ids[batch_of_token_ids]

        is_sob = self.is_sob_vocab[batch_of_token_ids]
        is_hit = self.is_hit_vocab[batch_of_token_ids]

        if self.id_soc is None:
            is_soc = torch.zeros((B, T), dtype=torch.bool, device=device)
        else:
            is_soc = batch_of_token_ids == self.id_soc

        if self.id_eoc is None:
            is_eoc = torch.zeros((B, T), dtype=torch.bool, device=device)
        else:
            is_eoc = batch_of_token_ids == self.id_eoc

        TYPE_DELIM = 0
        is_subd = type_ids == self.TYPE_SUBD
        is_delim = type_ids == TYPE_DELIM

        beat_idx_ids = torch.empty((B, T), dtype=torch.long, device=device)
        beat_pos_ids = torch.empty((B, T), dtype=torch.long, device=device)

        zeros_long = torch.zeros((B,), dtype=torch.long, device=device)
        true_bool = torch.ones((B,), dtype=torch.bool, device=device)
        false_bool = torch.zeros((B,), dtype=torch.bool, device=device)

        in_cycle = torch.zeros((B,), dtype=torch.bool, device=device)
        beat = torch.zeros((B,), dtype=torch.long, device=device)
        started = torch.zeros((B,), dtype=torch.bool, device=device)

        cur = torch.zeros((B,), dtype=torch.long, device=device)
        in_beat = torch.zeros((B,), dtype=torch.bool, device=device)

        for t in range(T):
            sob_t = is_sob[:, t]
            hit_t = is_hit[:, t]
            soc_t = is_soc[:, t]
            eoc_t = is_eoc[:, t]
            subd_t = is_subd[:, t]
            delim_t = is_delim[:, t]

            start_cycle = soc_t | ((~in_cycle) & sob_t)

            in_cycle = torch.where(start_cycle, true_bool, in_cycle)
            in_cycle = torch.where(eoc_t, false_bool, in_cycle)

            beat = torch.where(start_cycle, zeros_long, beat)
            started = torch.where(start_cycle, false_bool, started)

            inc = sob_t & in_cycle
            beat = torch.where(inc & started, beat + 1, beat)
            started = torch.where(inc, true_bool, started)

            beat_idx_ids[:, t] = torch.where(in_cycle, beat, zeros_long)

            reset = sob_t | subd_t
            end_or_boundary = delim_t & (~sob_t)

            in_beat = torch.where(reset, true_bool, in_beat)
            in_beat = torch.where(end_or_boundary, false_bool, in_beat)

            cur = torch.where(reset | end_or_boundary, zeros_long, cur)

            beat_pos_ids[:, t] = torch.where(in_beat, cur, zeros_long)

            cur = torch.where(hit_t & in_beat, cur + 1, cur)

        beat_idx_ids = beat_idx_ids.clamp(0, self.max_beats_per_cycle - 1)

        if self.max_beat_positions > 1:
            beat_pos_ids = beat_pos_ids.clamp(0, self.max_beat_positions - 1)
        else:
            beat_pos_ids.zero_()

        return beat_idx_ids, beat_pos_ids, is_hit

    def forward(
        self,
        batch_of_token_ids: torch.Tensor,
        beat_idx_ids: Optional[torch.Tensor] = None,
        beat_pos_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T = batch_of_token_ids.shape
        if T > self.context_size:
            raise ValueError(f"Sequence length {T} > context_size {self.context_size}")

        tok_emb = self.token_embeddings(batch_of_token_ids)

        type_ids = self.token_type_ids[batch_of_token_ids]

        if self.use_type_embeddings:
            type_emb = self.type_embeddings(type_ids)

            if self.concat_type_embeddings:
                base_emb = self.type_concat_projection(
                    torch.cat([tok_emb, type_emb], dim=-1)
                )
            else:
                base_emb = tok_emb + type_emb
        else:
            base_emb = tok_emb

        if beat_idx_ids is None or beat_pos_ids is None:
            beat_idx_ids, beat_pos_ids, is_hit = self._compute_rhythm_ids(
                batch_of_token_ids,
                type_ids=type_ids,
            )
        else:
            beat_idx_ids = beat_idx_ids.to(
                device=batch_of_token_ids.device,
                dtype=torch.long,
                non_blocking=True,
            )

            beat_pos_ids = beat_pos_ids.to(
                device=batch_of_token_ids.device,
                dtype=torch.long,
                non_blocking=True,
            )

        beat_idx_ids = beat_idx_ids.clamp(0, self.max_beats_per_cycle - 1)

        if self.max_beat_positions > 1:
            beat_pos_ids = beat_pos_ids.clamp(0, self.max_beat_positions - 1)
        else:
            beat_pos_ids = torch.zeros_like(beat_pos_ids)

        is_hit = self.is_hit_vocab[batch_of_token_ids]

        beat_pos_emb = self.beat_positional_embeddings(beat_pos_ids)
        beat_idx_emb = self.beat_idx_embeddings(beat_idx_ids)
        fixed_pe = self.fixed_sinusoidal_pe[:T].unsqueeze(0)
        pos_add = fixed_pe + beat_pos_emb * is_hit.unsqueeze(-1).to(beat_pos_emb.dtype)

        x = base_emb + pos_add + beat_idx_emb
        x = self.dropout(x)

        attention_mask = self.causal_mask[:T, :T]
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)

        x = self.layer_normalization(x)
        logits = self.head(x)
        return logits


def checkpoint_model_config(checkpoint: dict[str, any], run_dir: Optional[Union[str, Path]] = None) -> dict[str, any]:
    run_cfg = {}
    if run_dir is not None:
        cfg_path = Path(run_dir) / "config.json"
        if cfg_path.exists():
            run_cfg = load_json(cfg_path)

    config = dict(run_cfg)
    config.update(checkpoint.get("config") or {})

    required = [
        "number_of_layers",
        "number_of_heads",
        "number_of_embeddings",
        "mlp_ratio",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise KeyError(
            "Checkpoint/run config is missing model configuration keys "
            f"{missing}. Re-save the checkpoint with config metadata."
        )

    config.setdefault("dropout", 0.0)
    config.setdefault(
        "use_type_embeddings",
        "type_embeddings.weight" in checkpoint["model_state"],
    )
    config.setdefault(
        "concat_type_embeddings",
        "type_concat_projection.weight" in checkpoint["model_state"],
    )
    config.setdefault("activation_name", "gelu")
    return config


def build_gpt_from_checkpoint(
    checkpoint: dict[str, any],
    model_config: dict[str, any],
    vocab: List[str],
    context_size: int,
):
    kwargs = dict(
        vocab=vocab,
        context_size=context_size,
        number_of_layers=int(model_config["number_of_layers"]),
        number_of_heads=int(model_config["number_of_heads"]),
        number_of_embeddings=int(model_config["number_of_embeddings"]),
        mlp_ratio=int(model_config["mlp_ratio"]),
        dropout=float(model_config.get("dropout", 0.0)),
        tie_weights=True,
        use_type_embeddings=bool(model_config.get("use_type_embeddings", False)),
        concat_type_embeddings=bool(model_config.get("concat_type_embeddings", False)),
        activation_name=str(model_config.get("activation_name", "gelu")),
    )

    try:
        return GPT(
            **kwargs,
            max_beat_positions=int(model_config.get("max_beat_positions", 8)),
        )
    except TypeError:
        return GPT(**kwargs)


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    run_dir: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[GPT, List[str], dict[str, any], dict[str, any], int, Path, torch.device]:

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    for key in ("model_state", "vocab", "context_size"):
        if key not in checkpoint:
            raise KeyError(f"Checkpoint missing required key: {key}")

    vocab = checkpoint["vocab"]
    if (
        not isinstance(vocab, list)
        or not vocab
        or not all(isinstance(token, str) for token in vocab)
    ):
        raise ValueError("checkpoint['vocab'] must be a non-empty list[str]")

    model_config = checkpoint_model_config(checkpoint, run_dir=run_dir)
    context_size = int(checkpoint.get("context_size", model_config.get("context_size")))

    model = build_gpt_from_checkpoint(
        checkpoint=checkpoint,
        model_config=model_config,
        vocab=vocab,
        context_size=context_size,
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device)
    model.eval()

    return model, vocab, checkpoint, model_config, context_size, checkpoint_path, device
