import math
import dataclasses
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


@dataclasses.dataclass
class TransformerConfig:
    output_size: int
    embedding_dim: int = 64
    num_layers: int = 5
    num_heads: int = 8
    num_hiddens_per_head: Optional[int] = None
    dropout_prob: float = 0.1
    widening_factor: int = 4
    use_embeddings: bool = True
    causal_masking: bool = False

    def __post_init__(self) -> None:
        if self.num_hiddens_per_head is None:
            self.num_hiddens_per_head = self.embedding_dim // self.num_heads
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                f"embedding_dim ({self.embedding_dim}) must be divisible by num_heads ({self.num_heads})."
            )


def shift_right(
    x: torch.Tensor,
    output_size: int
) -> torch.Tensor:
    
    x = torch.argmax(x, dim=-1)
    if x.ndim == 1:
        x = x.unsqueeze(1)
    padded = F.pad(x, (1, 0), value=output_size)
    return F.one_hot(padded[:, :-1], num_classes=output_size + 1).to(torch.float32)


def sinusoidal_position_encoding(
    sequence_length: int,
    hidden_size: int,
    max_timescale: float = 10_000.0,
) -> torch.Tensor:
    
    position = torch.arange(sequence_length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, hidden_size, 2, dtype=torch.float32)
        * (-math.log(max_timescale) / hidden_size)
    )
    pe = torch.zeros(sequence_length, hidden_size, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class MultiHeadDotProductAttention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        num_hiddens_per_head: int,
        embedding_dim: int,
    ) -> None:
        
        super().__init__()
        self._num_heads = num_heads
        self._num_hiddens_per_head = num_hiddens_per_head

        num_hiddens = num_heads * num_hiddens_per_head
        self._q_proj = nn.Linear(embedding_dim, num_hiddens, bias=False)
        self._k_proj = nn.Linear(embedding_dim, num_hiddens, bias=False)
        self._v_proj = nn.Linear(embedding_dim, num_hiddens, bias=False)
        self._out_proj = nn.Linear(num_hiddens, embedding_dim, bias=False)

    def forward(
        self,
        inputs_q: torch.Tensor,
        inputs_kv: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        
        batch_size, sequence_length, _ = inputs_q.shape

        num_hiddens = self._num_hiddens_per_head * self._num_heads
        q = self._q_proj(inputs_q)
        k = self._k_proj(inputs_kv)
        v = self._v_proj(inputs_kv)

        new_shape = (batch_size, -1, self._num_heads, self._num_hiddens_per_head)
        q = q.reshape(new_shape)
        k = k.reshape(new_shape)
        v = v.reshape(new_shape)

        attention = torch.einsum('bthd,bThd->bhtT', q, k)
        attention *= 1.0 / math.sqrt(float(self._num_hiddens_per_head))

        if mask is not None:
            attention = attention.masked_fill(~mask.bool(),
                torch.finfo(attention.dtype).min)

        normalized_attention = torch.softmax(attention, dim=-1)

        output = torch.einsum('bhtT,bThd->bthd', normalized_attention, v)
        output = output.reshape(batch_size, sequence_length, num_hiddens)
        return self._out_proj(output)


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        config: TransformerConfig
    ):
        super().__init__()
        self.attention = MultiHeadDotProductAttention(
            num_heads=config.num_heads,
            num_hiddens_per_head=config.num_hiddens_per_head,
            embedding_dim=config.embedding_dim,
        )
        self.dropout = nn.Dropout(config.dropout_prob)
        self.norm1 = nn.LayerNorm(config.embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(config.embedding_dim,
            config.embedding_dim * config.widening_factor),
            nn.ReLU(),
            nn.Linear(config.embedding_dim * config.widening_factor,
            config.embedding_dim),
        )
        self.norm2 = nn.LayerNorm(config.embedding_dim)
        self.dropout2 = nn.Dropout(config.dropout_prob)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        
        attn_out = self.attention(x, x, mask=mask)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ff_out))
        return x


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        shared_embeddings: Optional[nn.Module] = None,
    ) -> None:
        
        super().__init__()
        self._config = config
        self._input_embedding = None
        if self._config.use_embeddings:
            self._input_embedding = shared_embeddings or nn.LazyLinear(
                config.embedding_dim, bias=False)
        self._layers = nn.ModuleList(
            [TransformerEncoderLayer(config) for _ in range(config.num_layers)])
        self._dropout = nn.Dropout(config.dropout_prob)

    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        
        if self._config.use_embeddings and self._input_embedding is not None:
            embeddings = self._input_embedding(x) * math.sqrt(self._config.embedding_dim)
        else:
            embeddings = x

        batch_size, sequence_length, embedding_size = embeddings.shape
        pos_encodings = sinusoidal_position_encoding(
            sequence_length=sequence_length,
            hidden_size=embedding_size,
            max_timescale=10_000,
        ).to(embeddings.device)
        h = embeddings + pos_encodings
        h = self._dropout(h)

        if self._config.causal_masking:
            causal_mask = torch.tril(
                torch.ones(
                (1, 1, sequence_length, sequence_length),
                device=h.device))
        else:
            causal_mask = None

        for layer in self._layers:
            h = layer(h, causal_mask)
        return h


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        config: TransformerConfig
    ):
        super().__init__()
        self.self_attention = MultiHeadDotProductAttention(
            num_heads=config.num_heads,
            num_hiddens_per_head=config.num_hiddens_per_head,
            embedding_dim=config.embedding_dim,
        )
        self.cross_attention = MultiHeadDotProductAttention(
            num_heads=config.num_heads,
            num_hiddens_per_head=config.num_hiddens_per_head,
            embedding_dim=config.embedding_dim,
        )
        self.dropout = nn.Dropout(config.dropout_prob)
        self.norm1 = nn.LayerNorm(config.embedding_dim)
        self.norm2 = nn.LayerNorm(config.embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(config.embedding_dim,
            config.embedding_dim * config.widening_factor),
            nn.ReLU(),
            nn.Linear(config.embedding_dim * config.widening_factor,
            config.embedding_dim),
        )
        self.norm3 = nn.LayerNorm(config.embedding_dim)
        self.dropout2 = nn.Dropout(config.dropout_prob)
        self.dropout3 = nn.Dropout(config.dropout_prob)

    def forward(
        self,
        x: torch.Tensor,
        encoded: torch.Tensor,
        self_mask: torch.Tensor,
    ) -> torch.Tensor:
        
        attn_out = self.self_attention(x, x, mask=self_mask)
        x = self.norm1(x + self.dropout(attn_out))

        cross_attn = self.cross_attention(x, encoded)
        x = self.norm2(x + self.dropout2(cross_attn))

        ff_out = self.ffn(x)
        x = self.norm3(x + self.dropout3(ff_out))
        return x


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        shared_embeddings: Optional[nn.Module] = None,
    ) -> None:
        
        super().__init__()
        self._config = config
        self._output_embeddings = nn.Linear(
            config.output_size + 1,
            config.embedding_dim,
            bias=False,
        ) if self._config.use_embeddings else None
        self._layers = nn.ModuleList(
            [TransformerDecoderLayer(config) for _ in range(config.num_layers)])
        self._dropout = nn.Dropout(config.dropout_prob)

    def forward(
        self,
        encoded: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        
        targets = shift_right(targets, self._config.output_size)

        if self._config.use_embeddings and self._output_embeddings is not None:
            output_embeddings = self._output_embeddings(targets) * math.sqrt(
                self._config.embedding_dim)
        else:
            output_embeddings = targets

        _, output_sequence_length, embedding_size = output_embeddings.shape

        pos_encodings = sinusoidal_position_encoding(
            sequence_length=output_sequence_length,
            hidden_size=embedding_size,
            max_timescale=10_000,
        ).to(output_embeddings.device)
        h = output_embeddings + pos_encodings
        h = self._dropout(h)

        causal_mask = torch.tril(
            torch.ones(
            (1, 1, output_sequence_length, output_sequence_length),
            device=h.device))

        for layer in self._layers:
            h = layer(h, encoded, causal_mask)

        return h


class Transformer(nn.Module):
    def __init__(
        self,
        config: TransformerConfig
    ):
        super().__init__()
        self._encoder = TransformerEncoder(config)
        self._decoder = TransformerDecoder(config)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self._decoder(self._encoder(inputs), targets)


class TransformerEncoderModel(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        return_all_outputs: bool
    ):
        super().__init__()
        self._encoder = TransformerEncoder(config)
        self._return_all_outputs = return_all_outputs
        self._output_w = nn.Linear(config.embedding_dim, config.output_size)

    def forward(
        self,
        inputs: torch.Tensor
    ) -> torch.Tensor:
        
        output = self._encoder(inputs)
        if not self._return_all_outputs:
            output = output[:, -1, :]
        return self._output_w(output)


class TransformerModel(nn.Module):
    def __init__(self, config: TransformerConfig, return_all_outputs: bool):
        super().__init__()
        self._transformer = Transformer(config)
        self._return_all_outputs = return_all_outputs
        self._output_w = nn.Linear(config.embedding_dim, config.output_size)

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        
        output = self._transformer(inputs, targets)
        if not self._return_all_outputs:
            output = output[:, -1, :]
        return self._output_w(output)


def make_transformer_encoder(
    output_size: int,
    embedding_dim: int = 64,
    num_layers: int = 5,
    num_heads: int = 8,
    widening_factor: int = 4,
    dropout_prob: float = 0.1,
    return_all_outputs: bool = False,
    causal_masking: bool = False,
) -> nn.Module:
    
    config = TransformerConfig(
        output_size=output_size,
        embedding_dim=embedding_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        widening_factor=widening_factor,
        dropout_prob=dropout_prob,
        causal_masking=causal_masking,
    )
    return TransformerEncoderModel(config, return_all_outputs)


def make_transformer(
    output_size: int,
    embedding_dim: int = 64,
    num_layers: int = 5,
    num_heads: int = 8,
    widening_factor: int = 4,
    dropout_prob: float = 0.1,
    return_all_outputs: bool = False,
) -> nn.Module:
    
    config = TransformerConfig(
        output_size=output_size,
        embedding_dim=embedding_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        widening_factor=widening_factor,
        dropout_prob=dropout_prob,
    )
    return TransformerModel(config, return_all_outputs)
