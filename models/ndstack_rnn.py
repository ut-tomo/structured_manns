from typing import Any, Mapping, NamedTuple, Optional, Union

import torch
from torch import nn
from torch.nn import functional as F

from models import rnn_core

_EPSILON = 0.001


class NDStack(NamedTuple):
    """The non-deterministic stack."""
    gamma: torch.Tensor  # Shape (B, T, T, Q, S, Q, S)
    alpha: torch.Tensor  # Shape (B, T, Q, S)
    top_stack: torch.Tensor  # Shape (B, S) or (B, Q * S)


def _update_stack(
    ndstack: NDStack,
    push_actions: torch.Tensor,
    pop_actions: torch.Tensor,
    replace_actions: torch.Tensor,
    timestep: int,
    read_states: bool = True
) -> NDStack:
    
    """Returns an updated Nondeterministic Stack."""
    gamma = ndstack.gamma
    alpha = ndstack.alpha
    device = gamma.device
    stack_size = gamma.shape[2]

    mask = torch.zeros((stack_size, stack_size), device=device, dtype=gamma.dtype)
    mask[timestep - 1, timestep] = 1.0
    new_push_gamma_t = torch.einsum('bqxry,tT->btTqxry', push_actions,
        mask)[:, :, timestep]

    index_k = torch.arange(start=0, end=stack_size, device=device).repeat(
        stack_size, 1)
    index_i = index_k.t()
    timestep_arr = torch.full((stack_size, stack_size), timestep, device=device)
    index_mask = torch.logical_and(index_k > index_i, index_k < timestep_arr - 1)
    index_mask = torch.einsum('tT,bqxry->btTqxry', index_mask,
        torch.ones_like(push_actions))
    new_pop_gamma_t = torch.einsum(
        'bikqxuy,bkuysz,bszr->biqxry',
        index_mask * gamma,
        gamma[:, :, timestep - 1],
        pop_actions,
    )

    new_replace_gamma_t = torch.einsum('biqxsz,bszry->biqxry',
        gamma[:, :, timestep - 1],
        replace_actions)

    new_gamma = gamma.clone()
    new_gamma[:, timestep] = new_replace_gamma_t + new_pop_gamma_t + new_push_gamma_t

    alpha_t = torch.einsum('biqx,biqxry->bry', alpha, new_gamma[:, :, timestep])
    new_alpha = alpha.clone()
    new_alpha[:, timestep] = alpha_t

    if read_states:
        batch_size = alpha_t.shape[0]
        obs = alpha_t.reshape(batch_size, -1)
    else:
        obs = torch.sum(alpha_t, dim=1)

    obs = obs / (torch.sum(obs, dim=-1, keepdim=True) + _EPSILON)
    return NDStack(new_gamma, new_alpha, top_stack=obs)


# First element is the NDStack, second is the current timestep, third is the
# hidden internal state.
_NDStackRnnState = tuple[NDStack, torch.Tensor, Union[torch.Tensor, tuple[torch.Tensor, ...]]]


class NDStackVanillaRNNCore(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        stack_symbols: int,
        stack_states: int,
        stack_size: int = 30,
        inner_core: Union[str, type[nn.Module]] = "rnn",
        read_states: bool = False,
        name: Optional[str] = None,
    ):
        del name
        super().__init__()
        if isinstance(inner_core, str):
            core_type = inner_core.lower()
        else:
            core_type = "lstm" if inner_core is rnn_core.VanillaLSTMCore else "rnn"

        if core_type == "lstm":
            self._core = rnn_core.VanillaLSTMCore(hidden_size)
        else:
            self._core = rnn_core.VanillaRNNCore(hidden_size)
        self.core = self._core

        self._stack_symbols = stack_symbols
        self._stack_states = stack_states
        self._stack_size = stack_size
        self._read_states = read_states
        total_actions = (
            (stack_states * stack_symbols)**2 +
            (stack_states**2 * stack_symbols) +
            (stack_states * stack_symbols)**2)
        self._action_w = nn.LazyLinear(total_actions)

    def forward(
        self, inputs: torch.Tensor, prev_state: _NDStackRnnState
    ) -> tuple[torch.Tensor, _NDStackRnnState]:
        ndstack, timestep, old_core_state = prev_state

        batch_size = ndstack.gamma.shape[0]
        inputs = torch.cat([inputs, ndstack.top_stack], dim=-1)
        new_core_output, new_core_state = self._core(inputs, old_core_state)

        n_push_actions = (self._stack_states * self._stack_symbols)**2
        n_pop_actions = self._stack_states**2 * self._stack_symbols
        n_replace_actions = (self._stack_states * self._stack_symbols)**2
        actions = self._action_w(new_core_output)
        actions = F.softmax(actions, dim=-1)

        push_actions = actions[:, :n_push_actions].reshape(
            batch_size, self._stack_states, self._stack_symbols, self._stack_states,
            self._stack_symbols)

        pop_actions = actions[:, n_push_actions:n_push_actions + n_pop_actions].reshape(
            batch_size, self._stack_states, self._stack_symbols, self._stack_states)

        replace_actions = actions[:, -n_replace_actions:].reshape(
            batch_size, self._stack_states, self._stack_symbols, self._stack_states,
            self._stack_symbols)

        new_ndstack = _update_stack(
            ndstack,
            push_actions,
            pop_actions,
            replace_actions,
            int(timestep[0].item()) + 1,
            read_states=self._read_states)
        return new_core_output, (new_ndstack, timestep + 1, new_core_state)

    def initial_state(self, batch_size: Optional[int],
        device: Optional[torch.device] = None) -> _NDStackRnnState:
        if device is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        core_state = self._core.initial_state(batch_size, device=device)

        gamma = torch.zeros(
            (batch_size, self._stack_size, self._stack_size, self._stack_states,
            self._stack_symbols, self._stack_states, self._stack_symbols),
            device=device)

        alpha = torch.zeros(
            (batch_size, self._stack_size, self._stack_states, self._stack_symbols),
            device=device)
        alpha[:, 0, 0, 0] = 1

        if self._read_states:
            top_stack = torch.zeros(
                (batch_size, self._stack_states * self._stack_symbols), device=device)
        else:
            top_stack = torch.zeros((batch_size, self._stack_symbols), device=device)

        ndstack = NDStack(gamma, alpha, top_stack)
        return ndstack, torch.zeros((batch_size,), dtype=torch.long, device=device), core_state
