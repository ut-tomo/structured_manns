import torch
import torch.nn as nn
from  torch.nn import functional as F
from typing import Optional, TYPE_CHECKING
from dataclasses import dataclass



#POP, PUSH, NO_OP.
_NUM_STACKOPERATIONS = 3



@dataclass
class StackState:
    elements: torch.Tensor # (B, S, D) 
    strengths: Optional[torch.Tensor] = None  # (B, S) for stratification, None for superposition

    def clone(self):
        return StackState(
            elements=self.elements.clone(), # value vectors
            strengths=None if self.strengths is None else self.strengths.clone(), # strength vectors
        )


@dataclass
class StackControl:
# For Superposition Stack
# probabilities: output of action neuron in Superposition Model
    probabilities: Optional[torch.Tensor] = None # (B, 3)

    # For Stratification Stack
    push_strength: Optional[torch.Tensor] = None # (B, 1)
    pop_strength: Optional[torch.Tensor] = None  # (B, 1)

    # Shared
    value_vector: Optional[torch.Tensor] = None   # (B, 1, D)



"""
Superposition stack inplementation
    following the paper from Joulin et al (2015):
    https://arxiv.org/abs/1503.01007
"""
def superposition_stack_update(stack: StackState, ctrl: StackControl) -> StackState:
    stack = stack.elements
    actions = ctrl.probabilities
    push_value = ctrl.value_vector

    batch_size, stack_size, stackemb_dim = stack.shape
    assert push_value.shape == (batch_size, 1, stackemb_dim), "push value shape error"
    assert actions.shape == (batch_size, _NUM_STACKOPERATIONS), "action shape error"
    push_position = torch.cat((push_value, stack[:, :-1, :]), dim=1)
    pop_position = torch.cat(
        (
        stack[:, 1:, :],
        torch.zeros(batch_size, 1, stackemb_dim, device=stack.device),
    ),
        dim=1,
    )
    no_op_position = stack

    a_push = actions[:, 0].view(batch_size, 1, 1)
    a_pop = actions[:, 1].view(batch_size, 1, 1)
    a_no_op = actions[:, 2].view(batch_size, 1, 1)
    new_stack = a_push * push_position + a_pop * pop_position + a_no_op * no_op_position
    return StackState(elements=new_stack, strengths=None)



"""
Stratification stack inplementation
    following the paper from Grefenstette et al (2015):
    https://arxiv.org/abs/1506.02516
"""
def stratification_stack_update(state: StackState, ctrl: StackControl) -> StackState:
    """
    Implemented referring to the definition of Neural Stack from Grefenstette et al (2015)
    Note:
    The update rule is slightly modified as follows:
    - Inverted index form
    - Fintite Capacity approximation
    """
    values = state.elements
    strengths = state.strengths
    assert strengths is not None, "stratification stack needs strengths in state"

    push_value = ctrl.value_vector
    push_strength = ctrl.push_strength
    pop_strength = ctrl.pop_strength

    B, S, D = values.shape
    assert strengths.shape == (B, S)
    assert push_value is not None and push_value.shape == (B, 1, D)
    assert push_strength is not None and pop_strength is not None

    # shape normalize
    if push_strength.dim() == 1:
        push_strength = push_strength.view(B, 1)
    if pop_strength.dim() == 1:
        pop_strength = pop_strength.view(B, 1)

        # make sure in [0,1]
    s = strengths.clamp(0.0, 1.0) # (B,S)
    d = push_strength.clamp(0.0, 1.0) # (B,1)
    u = pop_strength.clamp(0.0, 1.0) # (B,1)

    prefix_excl = torch.cumsum(s, dim=1) - s # sum of strengths excluding current position (B,S)
    remaining = F.relu(u - prefix_excl) # remaining[i] = max(0, u - sum_{j < i} s[j]) (B,S)
    removed = torch.minimum(s, remaining)
    s_after_pop = (s - removed).clamp(0.0, 1.0) 


    new_values = torch.cat([push_value, values[:, :-1, :]], dim=1) # (B,S,D)
    new_strengths = torch.cat([d, s_after_pop[:, :-1]], dim=1) # (B,S)

    return StackState(elements=new_values, strengths=new_strengths)



def read_stack(stack: StackState, scheme: str) -> torch.Tensor:
    values = stack.elements

    if scheme == "superposition":
        return stack.elements[:, 0, :] # read top element 

    elif scheme == "stratification":
        assert stack.strengths is not None, "stratification read requires strengths"
        strengths = stack.strengths.clamp(0.0, 1.0) # make sure in [0,1]
        # prefix sum excluding self: sum_{j<i} s[j]
        prefix_excl = torch.cumsum(strengths, dim=1) - strengths
        # remaining capacity up to 1.0
        remaining = torch.relu(1.0 - prefix_excl)
        # read weights
        w = torch.minimum(strengths, remaining)
        # weighted sum
        return torch.sum(values * w.unsqueeze(-1), dim=1)

    else:
        raise ValueError(f"Unknown scheme: {scheme}")  