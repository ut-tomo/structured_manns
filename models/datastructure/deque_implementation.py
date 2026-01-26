import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple

_ABS_EPS_EMPTY = 1e-6
_REL_EPS_EMPTY = 1e-3


def _d_to_zero(values: torch.Tensor) -> torch.Tensor:
    """
    Same Scheme as Queue: Distance to zero per slot (B,L).
    """
    return torch.norm(values, dim=2)


def _is_empty(values: torch.Tensor) -> torch.Tensor:
    """Same Scheme as Queue"""
    dist = _d_to_zero(values)
    ref = torch.quantile(dist, 0.9, dim=1, keepdim=True)
    thr = torch.maximum(torch.tensor(_ABS_EPS_EMPTY, device=values.device, dtype=values.dtype), _REL_EPS_EMPTY * ref)
    return dist <= thr



@dataclass
class DequeState:
    elements: torch.Tensor # (B, L, D) where L is even (2S slots)
    strengths: Optional[torch.Tensor] = None # (B, 2S) for stratification, None for superposition

    def clone(self):
        return DequeState(
            elements=self.elements.clone(),
            strengths=None if self.strengths is None else self.strengths.clone(),
        )


@dataclass
class DequeControl:
# Superposition Deque
    probabilities: Optional[torch.Tensor] = None  # (B,5): top_push, top_pop, bot_push, bot_pop, noop
    # For Stratification Deque
    top_push_strength: Optional[torch.Tensor] = None  # (B, 1)
    top_pop_strength: Optional[torch.Tensor] = None   # (B, 1)
    bot_push_strength: Optional[torch.Tensor] = None  # (B, 1)
    bot_pop_strength: Optional[torch.Tensor] = None   # (B, 1)

    # Shared
    value_vector: Optional[torch.Tensor] = None   # (B, 1, D)


def _get_deque_length(values: torch.Tensor) -> torch.Tensor:
    """
    Same Scheme as Queue:
    Infer deque length from element norms (queue-style).
    Returns the number of non-empty elements from index 0.
    """
    B, L, _ = values.shape
    is_empty = _is_empty(values)
    idx = torch.arange(L, device=values.device).view(1, L).expand(B, L)
    # Find last non-empty slot (equivalently, first empty from the tail side)
    last_nonempty = torch.max(torch.where(~is_empty, idx, torch.full_like(idx, -1)), dim=1).values  # (B,)
    length = last_nonempty + 1  # 0..L
    return length



def read_superposition_deque(state: DequeState) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read endpoints for superposition deque using queue-style length detection."""
    values = state.elements
    B, L, D = values.shape
    length = _get_deque_length(values)
    gate = (length > 0).to(values).view(B, 1)
    bot_idx = torch.clamp(length - 1, min=0, max=L - 1)
    bot_mask = F.one_hot(bot_idx, num_classes=L).to(values.dtype).unsqueeze(-1)
    r_top = gate * values[:, 0, :]
    r_bot = gate * torch.sum(values * bot_mask, dim=1)
    return r_top, r_bot



def superposition_deque_update(state: DequeState, ctrl: DequeControl) -> DequeState:
    """Update superposition deque with fixed TOP (index 0) and queue-style bottom."""
    deque = state.elements
    B, S, D = deque.shape
    assert S % 2 == 0, "Deque uses 2S slots; elements second dim should be even"

    #assert ctrl.top_logits.shape == (B, 3), f"top_logits must be (B,3), got {ctrl.top_logits.shape}"
    #assert ctrl.bot_logits.shape == (B, 3), f"bot_logits must be (B,3), got {ctrl.bot_logits.shape}"

    pushed_val = ctrl.value_vector
    assert pushed_val is not None and pushed_val.shape == (B, 1, D), "value_vector shape mismatch"

    length = _get_deque_length(deque)

    allow_push = (length < S).to(deque).view(B, 1, 1)
    allow_pop = (length > 0).to(deque).view(B, 1, 1)

    actions = ctrl.probabilities  # (B,5): top_push, top_pop, bot_push, bot_pop, noop)
    raw_top_push = actions[:, 0].view(B, 1, 1)
    raw_top_pop = actions[:, 1].view(B, 1, 1)
    raw_bot_push = actions[:, 2].view(B, 1, 1)
    raw_bot_pop = actions[:, 3].view(B, 1, 1)
    raw_noop = actions[:, 4].view(B, 1, 1)
    

    top_push_position = torch.cat([pushed_val, deque[:, :-1, :]], dim=1)
    top_pop_position = torch.cat(
        [deque[:, 1:, :], torch.zeros(B, 1, D, device=deque.device, dtype=deque.dtype)],
        dim=1,
    )

    first_empty = length
    empty_vec = torch.zeros(B, 1, D, device=deque.device, dtype=deque.dtype)

    # ENQUEUE style: add to tail (first_empty position)
    tail_idx = torch.clamp(first_empty.long(), max=S - 1)
    tail_mask = F.one_hot(tail_idx, num_classes=S).to(deque.dtype).unsqueeze(-1)
    bot_push_position = deque * (1.0 - tail_mask) + tail_mask * pushed_val

    # Dequeue from tail: remove last occupied element (no shift).
    tail_pop_idx = torch.clamp(length - 1, min=0, max=S - 1)
    tail_pop_mask = F.one_hot(tail_pop_idx.long(), num_classes=S).to(deque.dtype).unsqueeze(-1)
    bot_pop_position = deque * (1.0 - tail_pop_mask)
    noop_position = deque
    
    a_top_push = raw_top_push * allow_push
    a_top_pop = raw_top_pop * allow_pop
    a_bot_push = raw_bot_push * allow_push
    a_bot_pop = raw_bot_pop * allow_pop
    a_noop = raw_noop + (raw_top_push - a_top_push) + (raw_top_pop - a_top_pop)
    a_noop = a_noop + (raw_bot_push - a_bot_push) + (raw_bot_pop - a_bot_pop)
    new_deque = (
        a_top_push * top_push_position +
        a_top_pop * top_pop_position +
        a_bot_push * bot_push_position +
        a_bot_pop * bot_pop_position +
        a_noop * noop_position
    )
    return DequeState(elements=new_deque, strengths=None)



def _shape_to_B1(x: torch.Tensor, B: int) -> torch.Tensor:
    """Accept (B,) or (B,1) and return (B,1)."""
    if x.dim() == 1:
        return x.view(B, 1)
    return x


def _pop_from_top(strengths: torch.Tensor, u_top: torch.Tensor) -> torch.Tensor:
    """
    Pop amount u_top from the TOP end (highest index).
    strengths: (B, L), u_top: (B,1)
    """
    s = strengths
    # traverse from top: use suffix sums excluding self (sum_{j>i} s[j])
    suffix_excl = torch.flip(torch.cumsum(torch.flip(s, dims=[1]), dim=1), dims=[1]) - s  # (B,L)
    # remaining deletion at position i: max(0, u_top - sum_{j>i} s[j])
    remaining = F.relu(u_top - suffix_excl)  # broadcast (B,1) over L
    removed = torch.minimum(s, remaining)
    return (s - removed).clamp(0.0, 1.0)


def _pop_from_bottom(strengths: torch.Tensor, u_bot: torch.Tensor) -> torch.Tensor:
    """
    Pop amount u_bot from the BOTTOM end (lowest index).
    strengths: (B, L), u_bot: (B,1)
    """
    s = strengths
    # traverse from bottom: prefix sums excluding self (sum_{j<i} s[j])
    prefix_excl = torch.cumsum(s, dim=1) - s
    remaining = F.relu(u_bot - prefix_excl)
    removed = torch.minimum(s, remaining)
    return (s - removed).clamp(0.0, 1.0)


def strat_deque_reader(strengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Read weights for stratification deque.
    Consumes strength mass from each end until total mass reaches 1.
    Returns (w_top, w_bot) each shaped (B, L).
    """
    s = strengths.clamp(0.0, 1.0)

    # Top read: suffix_excl = sum_{j>i} s[j]
    suffix_incl = torch.flip(torch.cumsum(torch.flip(s, dims=[1]), dim=1), dims=[1])
    suffix_excl = suffix_incl - s
    remaining_top = F.relu(1.0 - suffix_excl)
    w_top = torch.minimum(s, remaining_top)

    # Bottom read: prefix_excl = sum_{j<i} s[j]
    prefix_excl = torch.cumsum(s, dim=1) - s
    remaining_bot = F.relu(1.0 - prefix_excl)
    w_bot = torch.minimum(s, remaining_bot)

    return w_top, w_bot



def stratification_deque_update(state: DequeState, ctrl: DequeControl) -> DequeState:
    """
    Stratification DeQue update, follows the definition of Neural Deque by Grefenstette et al. (2015)
    with fixed-capacity approximation (2S slots) and tensor shifts.
        - First pop from TOP, then pop from BOTTOM, then push at both ends.
    """
    deque = state.elements
    strengths = state.strengths
    assert strengths is not None, "stratification deque needs strengths in state"

    B, L, D = deque.shape
    assert strengths.shape == (B, L), f"strengths must be (B,{L})"
    assert L % 2 == 0, "Deque uses 2S slots; elements second dim should be even"

    # required controls
    v_top = ctrl.value_vector
    v_bot = ctrl.value_vector
    d_top = ctrl.top_push_strength
    d_bot = ctrl.bot_push_strength
    u_top = ctrl.top_pop_strength
    u_bot = ctrl.bot_pop_strength

    assert v_top is not None and v_top.shape == (B, 1, D)
    assert v_bot is not None and v_bot.shape == (B, 1, D)
    assert d_top is not None and d_bot is not None and u_top is not None and u_bot is not None

    d_top = _shape_to_B1(d_top, B).clamp(0.0, 1.0)
    d_bot = _shape_to_B1(d_bot, B).clamp(0.0, 1.0)
    u_top = _shape_to_B1(u_top, B).clamp(0.0, 1.0)
    u_bot = _shape_to_B1(u_bot, B).clamp(0.0, 1.0)

    s = strengths.clamp(0.0, 1.0)
    # pop from TOP
    s_after_top = _pop_from_top(s, u_top)
    # pop from BOTTOM
    s_after_both = _pop_from_bottom(s_after_top, u_bot)

    # push at both ends + shift center
    new_values = torch.cat([v_bot, deque[:, :-1, :]], dim=1)
    new_values[:, -1:, :] = v_top # overwrite top slot with v_top
    # strengths shift analogously: insert d_bot at 0, d_top at L-1, shift old by +1
    new_strengths = torch.cat([d_bot, s_after_both[:, :-1]], dim=1)
    new_strengths[:, -1:] = d_top

    return DequeState(elements=new_values, strengths=new_strengths)


def read_stratification_deque(state: DequeState) -> Tuple[torch.Tensor, torch.Tensor]:
    deque = state.elements
    strengths = state.strengths
    assert strengths is not None, "stratification deque read requires strengths"

    B, L, D = deque.shape
    assert strengths.shape == (B, L), f"strengths must be (B,{L})"
    assert L % 2 == 0, "Deque uses 2S slots; elements second dim should be even"

    w_top, w_bot = strat_deque_reader(strengths)
    r_top = torch.sum(deque * w_top.unsqueeze(-1), dim=1)
    r_bot = torch.sum(deque * w_bot.unsqueeze(-1), dim=1)
    return r_top, r_bot

def read_deque(state: DequeState, scheme: str) -> tuple[torch.Tensor, torch.Tensor]:
    if scheme == "superposition":
        return read_superposition_deque(state)

    elif scheme == "stratification":
        return read_stratification_deque(state)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")
