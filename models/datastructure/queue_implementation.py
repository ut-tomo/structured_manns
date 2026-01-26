import torch
from torch.nn import functional as F
from dataclasses import dataclass
from typing import Optional



# Enqueue, Dequeue, No-Op.
_NUM_QUEUEOPERATIONS = 3
_ABS_EPS_EMPTY = 1e-6
_REL_EPS_EMPTY = 1e-3



@dataclass
class QueueState:
    elements: torch.Tensor # (B, S, D)  
    strengths: Optional[torch.Tensor] = None # stratification: (B,S)

    def __init__(
        self,
        elements: torch.Tensor,
        strengths: Optional[torch.Tensor] = None,
    ):
        self.elements = elements
        self.strengths = strengths

    def clone(self):
        return QueueState(
            elements=self.elements.clone(), # value vectors
            strengths=None if self.strengths is None else self.strengths.clone(),
        )


@dataclass
class QueueControl:
# For Superposition Queue
    probabilities: Optional[torch.Tensor] = None # (B, 3)

    # For Stratification Queue
    enqueue_strength: Optional[torch.Tensor] = None # (B, 1)
    dequeue_strength: Optional[torch.Tensor] = None  # (B, 1)

    # Shared
    value_vector: Optional[torch.Tensor] = None   # (B, 1, D)


def _d_to_zero(values: torch.Tensor) -> torch.Tensor:
    """
    Distance to empty (zeros) per slot (B,S).
    Used to infer whether a slot is empty.
    """
    return torch.norm(values, dim=2)


def _is_empty(values: torch.Tensor) -> torch.Tensor:
    """
    Return boolean mask (B,S) using robust threshold: max(abs_eps, rel_eps * quantile_0.9(dist)).
    For its robustness, absolute and relative epsilons are used.
    0: non-empty, 1: empty
    """
    dist = _d_to_zero(values)
    ref = torch.quantile(dist, 0.9, dim=1, keepdim=True)
    thr = torch.maximum(torch.tensor(_ABS_EPS_EMPTY, device=values.device, dtype=values.dtype), _REL_EPS_EMPTY * ref)
    return dist <= thr


def _get_queue_length(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, S, _ = values.shape
    is_empty = _is_empty(values)
    idx = torch.arange(S, device=values.device).view(1, S).expand(B, S)
    last_nonempty = torch.max(torch.where(~is_empty, idx, torch.full_like(idx, -1)), dim=1).values  # (B,)
    length = last_nonempty + 1  # 0..S
    first_empty = length  # same shape
    return length, first_empty


def read_queue(queue: QueueState, scheme: str) -> torch.Tensor:
    values = queue.elements  # (B,S,D)

    if scheme == "superposition":
        B, _, _ = values.shape
        length, _ = _get_queue_length(values)
        gate = (length > 0).to(values).view(B, 1)
        head = values[:, 0, :]
        return gate * head

    elif scheme == "stratification":
        assert queue.strengths is not None, "stratification read requires strengths"
        s = queue.strengths.clamp(0.0, 1.0)  # (B,S)
        prefix_excl = torch.cumsum(s, dim=1) - s
        remaining = torch.relu(1.0 - prefix_excl)
        w = torch.minimum(s, remaining)       # (B,S)
        return torch.sum(values * w.unsqueeze(-1), dim=1)

    else:
        raise ValueError(f"Unknown scheme: {scheme}")



def superposition_queue_update(state: QueueState, ctrl: QueueControl) -> QueueState:
    """
    Queue implementation based on superpositioned operations.
    Enqueue adds to tail (first empty position), Dequeue removes from head (index 0) and shifts left.
    """
    actions = ctrl.probabilities  # (B,3)
    enqueue_value = ctrl.value_vector # (B,1,D)

    queue= state.elements # (B,S,D)

    assert actions is not None, "superposition queue requires ctrl.probabilities"
    assert enqueue_value is not None, "superposition queue requires ctrl.value_vector"

    B, S, D = queue.shape
    length, first_empty = _get_queue_length(queue)
    assert enqueue_value.shape == (B, 1, D)
    assert actions.shape == (B, _NUM_QUEUEOPERATIONS)

    p_enq = actions[:, 0:1]
    p_deq = actions[:, 1:2]
    p_noop = actions[:, 2:3]

    allow_enq = (first_empty < S).to(queue).view(B, 1)
    allow_deq = (length > 0).to(queue).view(B, 1)
    p_enq = p_enq * allow_enq
    p_deq = p_deq * allow_deq

    empty_vec = torch.zeros(B, 1, D, device=queue.device, dtype=queue.dtype)

    # ENQUEUE: add to tail (first_empty position)
    tail_idx = torch.clamp(first_empty.long(), max=S - 1)
    tail_mask = F.one_hot(tail_idx, num_classes=S).to(queue.dtype).unsqueeze(-1)
    values_enq = queue * (1.0 - tail_mask) + tail_mask * enqueue_value

    # DEQUEUE: remove from HEAD (index 0) and shift left
    # [v0, v1, v2, v3, 0] -> [v1, v2, v3, 0, 0]
    values_deq = torch.cat([queue[:, 1:, :], empty_vec], dim=1)
    values_noop = queue

    new_queue = (
        p_enq.view(B, 1, 1) * values_enq
        + p_deq.view(B, 1, 1) * values_deq
        + p_noop.view(B, 1, 1) * values_noop
    )

    return QueueState(
        elements=new_queue,
        strengths=None,
    )



"""
Stratification queue inplementation
    following the definition of Neural Queue from Grefenstette et al (2015):
    https://arxiv.org/abs/1506.02516
"""
def stratification_queue_update(state: QueueState, ctrl: QueueControl) -> QueueState:

    queue = state.elements
    strengths = state.strengths
    assert strengths is not None, "stratification queue needs strengths in state"

    enqueue_value = ctrl.value_vector
    enqueue_strength = ctrl.enqueue_strength
    dequeue_strength = ctrl.dequeue_strength

    B, S, D = queue.shape
    assert strengths.shape == (B, S)
    assert enqueue_value is not None and enqueue_value.shape == (B, 1, D)
    assert enqueue_strength is not None and dequeue_strength is not None

    # shape normalize
    if enqueue_strength.dim() == 1:
        enqueue_strength = enqueue_strength.view(B, 1)
    if dequeue_strength.dim() == 1:
        dequeue_strength = dequeue_strength.view(B, 1)

        # clamp to [0,1]
    s = strengths.clamp(0.0, 1.0) # (B,S)
    d = enqueue_strength.clamp(0.0, 1.0) # (B,1)
    u = dequeue_strength.clamp(0.0, 1.0) # (B,1)

    # For each position i, remove = min(s[i], max(0, u - sum_{j<i} s[j])).
    prefix_excl = torch.cumsum(s, dim=1) - s # sum_{j<i} s[j]
    remaining = F.relu(u - prefix_excl) # remaining[i] = max(0, u - sum_{j < i} s[j]) 
    removed = torch.minimum(s, remaining)
    s_after_dequeue = (s - removed).clamp(0.0, 1.0)

    # ENQUEUE at BACK (highest index):
    new_queue = torch.cat([queue[:, 1:, :], enqueue_value], dim=1)
    new_strengths = torch.cat([s_after_dequeue[:, 1:], d], dim=1) 
    return QueueState(elements=new_queue, strengths=new_strengths)