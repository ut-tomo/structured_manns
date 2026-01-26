from typing import Any, Callable, Optional

import torch
from torch import nn
from torch.nn import functional as F

from models.activation import Activation, Mode
from models.structured_memory_rnn import Structured_MemoryRNN_Core
from models import ntm


class SimpleRNNModel(nn.Module):
    """Baseline RNN/LSTM using torch built-ins"""

    def __init__(
        self,
        output_size: int,
        rnn_type: str = "rnn",
        hidden_size: int = 128,
        num_layers: int = 1,
        return_all_outputs: bool = False,
        input_window: int = 1,
        **_: Any,
    ):
        super().__init__()
        self._return_all_outputs = return_all_outputs
        self._input_window = input_window
        self._hidden_size = hidden_size
        self._rnn_type = rnn_type
        self._num_layers = num_layers
        self._input_proj = nn.LazyLinear(hidden_size)
        if self._rnn_type == "lstm":
            self._rnn = nn.LSTM(
                input_size=hidden_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
            )
        else:
            self._rnn = nn.RNN(
                input_size=hidden_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                nonlinearity="tanh",
                batch_first=True,
            )
        self._output_w = nn.LazyLinear(output_size)

    def forward(
        self,
        x: torch.Tensor,
        input_length: int = 1
    ) -> torch.Tensor:
        
        batch_size, seq_length, embed_size = x.shape
        device = x.device
        if seq_length % self._input_window != 0:
            pad_length = self._input_window - (seq_length % self._input_window)
            padding = torch.zeros(
                batch_size, pad_length, embed_size, device=device, dtype=x.dtype
            )
            x = torch.cat([x, padding], dim=1)

        new_seq_length = x.shape[1]
        x = x.reshape(
            batch_size, new_seq_length // self._input_window, self._input_window * embed_size
        )

        x = self._input_proj(x)

        if self._rnn_type == "lstm":
            h0 = torch.zeros(
                self._num_layers, batch_size, self._hidden_size, device=device, dtype=x.dtype
            )
            c0 = torch.zeros_like(h0)
            outputs, _ = self._rnn(x, (h0, c0))
        else:
            h0 = torch.zeros(
                self._num_layers, batch_size, self._hidden_size, device=device, dtype=x.dtype
            )
            outputs, _ = self._rnn(x, h0)

        if not self._return_all_outputs:
            outputs = outputs[:, -1, :]
        outputs = F.relu(outputs)
        return self._output_w(outputs)


class RNNModel(nn.Module):
    def __init__(
        self,
        output_size: int,
        rnn_core: type[nn.Module],
        return_all_outputs: bool = False,
        input_window: int = 1,
        **rnn_kwargs: Any,
    ):
        super().__init__()
        self._core = rnn_core(**rnn_kwargs)
        self._return_all_outputs = return_all_outputs
        self._input_window = input_window
        self._output_w = nn.LazyLinear(output_size)

    def forward(self, x: torch.Tensor, input_length: int = 1, hard_operation: bool = False) -> torch.Tensor:
        batch_size, seq_length, embed_size = x.shape
        device = x.device
        if seq_length % self._input_window != 0:
            pad_length = self._input_window - (seq_length % self._input_window)
            padding = torch.zeros(batch_size, pad_length, embed_size, device=device, dtype=x.dtype)
            x = torch.cat([x, padding], dim=1)

        new_seq_length = x.shape[1]
        x = x.reshape(batch_size, new_seq_length // self._input_window, self._input_window * embed_size)

        if getattr(self._core, "requires_input_length", False):
            state = self._core.initial_state(batch_size, input_length, device=device)
        else:
            state = self._core.initial_state(batch_size, device=device)

        use_hard = hard_operation or (not self.training) # Use hard operation during eval
        
        outputs = []
        for t in range(x.shape[1]):
            if hasattr(self._core.forward, '__code__') and 'hard_operation' in self._core.forward.__code__.co_varnames:
                out, state = self._core(x[:, t], state, hard_operation=use_hard)
            else:
                out, state = self._core(x[:, t], state)
            outputs.append(out)
        output = torch.stack(outputs, dim=1)
        output = output.reshape(batch_size, new_seq_length, -1)

        if not self._return_all_outputs:
            output = output[:, -1, :]
        output = F.relu(output)
        return self._output_w(output)

def make_rnn(
    output_size: int,
    rnn_core: type[nn.Module],
    return_all_outputs: bool = False,
    input_window: int = 1,
    **rnn_kwargs: Any,
) -> Callable[[torch.Tensor], torch.Tensor]:

    core_name = getattr(rnn_core, "__name__", "")
    if core_name in ("VanillaRNNCore", "VanillaLSTMCore"):
        rnn_type = "lstm" if core_name == "VanillaLSTMCore" else "rnn"
        kwargs = dict(rnn_kwargs)
        hidden_size = kwargs.pop("hidden_size", 128)
        num_layers = kwargs.pop("num_layers", 1)
        return SimpleRNNModel(
            output_size=output_size,
            rnn_type=rnn_type,
            hidden_size=hidden_size,
            num_layers=num_layers,
            return_all_outputs=return_all_outputs,
            input_window=input_window,
            **kwargs,
        )

    return RNNModel(
        output_size=output_size,
        rnn_core=rnn_core,
        return_all_outputs=return_all_outputs,
        input_window=input_window,
        **rnn_kwargs,
    )


class StructuredMemoryRNNModel(nn.Module):
    def __init__(
        self,
        output_size: int,
        hidden_size: int,
        mem_size: int = 500,
        mem_emb_dim: int = 8,
        memory_update_scheme: str = "superposition",
        datastructure: str = "stack",
        inner_core: str = "rnn",
        return_all_outputs: bool = False,
        input_window: int = 1,
        high_order_decision: bool = False,
        action_activation: Activation = "default",
        action_mode: Mode = "none",
        action_tau: float = 1.0,
        # gate_* parameters kept for backward compatibility but not used
        gate_activation: Activation = "default",
        gate_mode: Mode = "none",
        gate_tau: float = 1.0,
        gate_threshold: float = 0.5,
    ):
        super().__init__()
        self._core = Structured_MemoryRNN_Core(
            hidden_size=hidden_size,
            output_size=output_size,
            vocab_size=hidden_size,
            inner_core=inner_core,
            mem_size=mem_size,
            mem_emb_dim=mem_emb_dim,
            memory_update_scheme=memory_update_scheme,
            datastructure=datastructure,
            high_order_decision=high_order_decision,
            action_activation=action_activation,
            action_mode=action_mode,
            action_tau=action_tau,
        )
        self._return_all_outputs = return_all_outputs
        self._input_window = input_window
        self._action_activation = action_activation
        self._action_mode = action_mode
        self.input_proj = nn.LazyLinear(hidden_size)
        self.output_w = nn.Linear(hidden_size, output_size)

    def forward(
        self,
        x: torch.Tensor,
        input_length: Optional[int] = None,
        tau: Optional[float] = None,
        hard_operation: Optional[bool] = None,
    ) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        batch_size, seq_length, embed_size = x.shape
        device = x.device
        if seq_length % self._input_window != 0:
            pad_length = self._input_window - (seq_length % self._input_window)
            padding = torch.zeros(
                batch_size, pad_length, embed_size, device=device, dtype=x.dtype
            )
            x = torch.cat([x, padding], dim=1)

        new_seq_length = x.shape[1]
        x = x.reshape(
            batch_size, new_seq_length // self._input_window, self._input_window * embed_size
        )

        init_input_length = input_length if input_length is not None else seq_length
        stacks, core_state = self._core.initial_state(
            batch_size, input_length=init_input_length, device=device
        )
        
        use_hard = hard_operation if hard_operation is not None else (not self.training)
        
        embeds = self.input_proj(x)
        outputs = []
        for t in range(embeds.shape[1]):
            _, (stacks, core_state) = self._core(
                embeds[:, t, :], (stacks, core_state), 
                activation=self._action_activation,
                tau=tau, 
                hard_operation=use_hard, 
                activation_mode=self._action_mode
            )
            h_t = self._core._extract_h(core_state)
            outputs.append(self.output_w(h_t))
        output = torch.stack(outputs, dim=1)
        output = output.reshape(batch_size, new_seq_length, -1)
        if not self._return_all_outputs:
            output = output[:, -1, :]
        return output


def make_structured_memory_rnn(
    output_size: int,
    return_all_outputs: bool = False,
    input_window: int = 1,
    **kwargs,
) -> nn.Module:
    """Returns a StructuredMemoryRNNModel (interface aligned with make_rnn)."""
    if "hidden_size" not in kwargs:
        raise ValueError("hidden_size is required for structured memory RNN")
    return StructuredMemoryRNNModel(
        output_size=output_size,
        return_all_outputs=return_all_outputs,
        input_window=input_window,
        **kwargs,
    )


def make_ntm(
    output_size: int,
    return_all_outputs: bool = False,
    input_window: int = 1,
    **kwargs,
) -> nn.Module:
    """Returns an NTMModel (interface aligned with make_rnn)."""
    if "hidden_size" not in kwargs:
        raise ValueError("hidden_size is required for NTM model")
    return ntm.NTMModel(
        output_size=output_size,
        return_all_outputs=return_all_outputs,
        input_window=input_window,
        **kwargs,
    )
