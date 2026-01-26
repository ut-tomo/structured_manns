from typing import Any, NamedTuple, Optional

import torch
from torch import nn
from torch.nn import functional as F

from models import rnn_core

_EPSILON = 1e-8


class NTMState(NamedTuple):
    memory: torch.Tensor  # (B, N, W)
    read: torch.Tensor  # (B, W)
    read_weight: torch.Tensor  # (B, N)
    write_weight: torch.Tensor  # (B, N)
    controller: torch.Tensor  # (B, H)


class NTMCore(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        mem_size: int = 500,
        mem_dim: int = 8,
        shift_range: int = 1,
        memory_size: Optional[int] = None,
        memory_dim: Optional[int] = None,
        mem_width: Optional[int] = None,
        **core_kwargs: Any,
    ) -> None:
        super().__init__()
        if memory_size is not None:
            mem_size = memory_size
        if memory_dim is not None:
            mem_dim = memory_dim
        if mem_width is not None:
            mem_dim = mem_width

        self._mem_size = int(mem_size)
        self._mem_dim = int(mem_dim)
        self._hidden_size = int(hidden_size)
        self._shift_range = int(shift_range)
        self._shift_size = 2 * self._shift_range + 1
        self._interface_size = 4 * self._mem_dim + 2 * self._shift_size + 6

        self._controller = rnn_core.VanillaRNNCore(hidden_size=self._hidden_size)
        self._interface_linear = nn.Linear(self._hidden_size, self._interface_size)

    def _param_device(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _content_address(
        self, memory: torch.Tensor, key: torch.Tensor, beta: torch.Tensor
    ) -> torch.Tensor:
        # memory: (B, N, W), key: (B, W), beta: (B, 1)
        mem_norm = F.normalize(memory, dim=-1, eps=_EPSILON)
        key_norm = F.normalize(key, dim=-1, eps=_EPSILON).unsqueeze(1)
        similarity = torch.sum(mem_norm * key_norm, dim=-1)
        return F.softmax(beta * similarity, dim=-1)

    def _circular_convolution(
        self, weight: torch.Tensor, shift: torch.Tensor
    ) -> torch.Tensor:
        # weight: (B, N), shift: (B, 2S+1)
        shifted = torch.zeros_like(weight)
        shifts = range(-self._shift_range, self._shift_range + 1)
        for idx, amount in enumerate(shifts):
            shifted = shifted + shift[:, idx].unsqueeze(-1) * torch.roll(
                weight, shifts=amount, dims=1
            )
        return shifted

    def _sharpen(self, weight: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        weight = weight.clamp(min=_EPSILON)
        sharp = weight ** gamma
        return sharp / (torch.sum(sharp, dim=-1, keepdim=True) + _EPSILON)

    def _address(
        self,
        memory: torch.Tensor,
        key: torch.Tensor,
        beta: torch.Tensor,
        gate: torch.Tensor,
        shift: torch.Tensor,
        gamma: torch.Tensor,
        prev_weight: torch.Tensor,
    ) -> torch.Tensor:
        w_c = self._content_address(memory, key, beta)
        w_g = gate * w_c + (1.0 - gate) * prev_weight
        w_tilde = self._circular_convolution(w_g, shift)
        return self._sharpen(w_tilde, gamma)

    def _split_interface(self, interface: torch.Tensor) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        sizes = [
            self._mem_dim,  # k_r
            1,  # beta_r
            1,  # g_r
            self._shift_size,  # s_r
            1,  # gamma_r
            self._mem_dim,  # k_w
            1,  # beta_w
            1,  # g_w
            self._shift_size,  # s_w
            1,  # gamma_w
            self._mem_dim,  # erase
            self._mem_dim,  # add
        ]
        (
            k_r,
            beta_r,
            g_r,
            s_r,
            gamma_r,
            k_w,
            beta_w,
            g_w,
            s_w,
            gamma_w,
            erase,
            add,
        ) = torch.split(interface, sizes, dim=-1)

        beta_r = F.softplus(beta_r)
        beta_w = F.softplus(beta_w)
        g_r = torch.sigmoid(g_r)
        g_w = torch.sigmoid(g_w)
        s_r = F.softmax(s_r, dim=-1)
        s_w = F.softmax(s_w, dim=-1)
        gamma_r = 1.0 + F.softplus(gamma_r)
        gamma_w = 1.0 + F.softplus(gamma_w)
        erase = torch.sigmoid(erase)
        return k_r, beta_r, g_r, s_r, gamma_r, k_w, beta_w, g_w, s_w, gamma_w, erase, add

    def _write(
        self,
        memory: torch.Tensor,
        weight: torch.Tensor,
        erase: torch.Tensor,
        add: torch.Tensor,
    ) -> torch.Tensor:
        w = weight.unsqueeze(-1)
        e = erase.unsqueeze(1)
        a = add.unsqueeze(1)
        memory = memory * (1.0 - w * e)
        memory = memory + w * a
        return memory

    def _read(self, memory: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.sum(weight.unsqueeze(-1) * memory, dim=1)

    def initial_state(
        self,
        batch_size: int,
        input_length: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> NTMState:
        del input_length
        if device is None:
            device = self._param_device()
        memory = torch.zeros((batch_size, self._mem_size, self._mem_dim), device=device)
        read = torch.zeros((batch_size, self._mem_dim), device=device)
        read_weight = torch.zeros((batch_size, self._mem_size), device=device)
        write_weight = torch.zeros((batch_size, self._mem_size), device=device)
        read_weight[:, 0] = 1.0
        write_weight[:, 0] = 1.0
        controller_state = self._controller.initial_state(batch_size, device=device)
        return NTMState(
            memory=memory,
            read=read,
            read_weight=read_weight,
            write_weight=write_weight,
            controller=controller_state,
        )

    def forward(
        self,
        inputs: torch.Tensor,
        prev_state: Optional[NTMState] = None,
        hard_operation: bool = False,
    ) -> tuple[torch.Tensor, NTMState]:
        del hard_operation
        batch_size = inputs.shape[0]
        if prev_state is None:
            prev_state = self.initial_state(batch_size, device=inputs.device)

        pre_memory, read, prev_read_w, prev_write_w, controller_state = prev_state

        assert pre_memory.shape == (batch_size, self._mem_size, self._mem_dim)
        assert read.shape == (batch_size, self._mem_dim)
        assert prev_read_w.shape == (batch_size, self._mem_size)
        assert prev_write_w.shape == (batch_size, self._mem_size)

        controller_input = torch.cat([inputs, read], dim=-1)
        controller_output, controller_state = self._controller(
            controller_input, controller_state
        )

        interface = self._interface_linear(controller_output)
        (
            k_r,
            beta_r,
            g_r,
            s_r,
            gamma_r,
            k_w,
            beta_w,
            g_w,
            s_w,
            gamma_w,
            erase,
            add,
        ) = self._split_interface(interface)
        
        read_weight = self._address(
            pre_memory, k_r, beta_r, g_r, s_r, gamma_r, prev_read_w
        )
        read = self._read(pre_memory, read_weight)

        write_weight = self._address(
            pre_memory, k_w, beta_w, g_w, s_w, gamma_w, prev_write_w
        )
        memory = self._write(pre_memory, write_weight, erase, add)

        output = torch.cat([controller_output, read], dim=-1)
        new_state = NTMState(
            memory=memory,
            read=read,
            read_weight=read_weight,
            write_weight=write_weight,
            controller=controller_state,
        )
        return output, new_state


class NTMModel(nn.Module):
    def __init__(
        self,
        output_size: int,
        hidden_size: int,
        mem_size: int = 128,
        mem_dim: int = 32,
        shift_range: int = 1,
        input_dim: Optional[int] = None,
        return_all_outputs: bool = False,
        input_window: int = 1,
        memory_size: Optional[int] = None,
        memory_dim: Optional[int] = None,
        mem_width: Optional[int] = None,
        **core_kwargs: Any,
    ) -> None:
        super().__init__()
        self._return_all_outputs = return_all_outputs
        self._input_window = input_window

        self._core = NTMCore(
            hidden_size=hidden_size,
            mem_size=mem_size,
            mem_dim=mem_dim,
            shift_range=shift_range,
            memory_size=memory_size,
            memory_dim=memory_dim,
            mem_width=mem_width,
            **core_kwargs,
        )

        if input_dim is None:
            self._input_proj = nn.LazyLinear(hidden_size)
        else:
            self._input_proj = nn.Linear(input_dim, hidden_size)
        self._output_w = nn.LazyLinear(output_size)

    def forward(
        self,
        x: torch.Tensor,
        input_length: Optional[int] = None,
        tau: Optional[float] = None,
        hard_operation: Optional[bool] = None,
    ) -> torch.Tensor:
        del tau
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
        state = self._core.initial_state(batch_size, input_length=init_input_length, device=device)

        use_hard = hard_operation if hard_operation is not None else (not self.training)

        embeds = self._input_proj(x)
        outputs = []
        for t in range(embeds.shape[1]):
            out, state = self._core(embeds[:, t], state, hard_operation=use_hard)
            outputs.append(self._output_w(out))

        output = torch.stack(outputs, dim=1)
        output = output.reshape(batch_size, new_seq_length, -1)
        if not self._return_all_outputs:
            output = output[:, -1, :]
        return output
