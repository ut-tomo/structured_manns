from dataclasses import dataclass
from typing import Optional
import torch

from models.datastructure.stack_implementation import (
    StackState, 
    StackControl, 
    superposition_stack_update, 
    stratification_stack_update,
)
from models.datastructure.queue_implementation import (
    QueueState,
    QueueControl,
    superposition_queue_update,
    stratification_queue_update,
    read_queue,
)
from models.datastructure.deque_implementation import (
    DequeState,
    DequeControl,
    stratification_deque_update,
    read_stratification_deque,
    superposition_deque_update,
    read_superposition_deque,
)



@dataclass
class MemoryState:
    buf: torch.Tensor # (B,S,D)
    strengths: Optional[torch.Tensor] # (B,S) or None
    kind: str # "stack", ...
    scheme: str # "superposition" or "stratification"

    def as_stack(self) -> StackState:
        return StackState(
            elements=self.buf, 
            strengths=self.strengths
        )

    def as_queue(self) -> QueueState:
        return QueueState(
            elements=self.buf,
            strengths=self.strengths,
        )

    def as_deque(self) -> DequeState:
        return DequeState(
            elements=self.buf,
            strengths=self.strengths,
        )



@dataclass
class MemoryControl:
# FOR SUPERPOSITION STACK, QUEUE
    probabilities: Optional[torch.Tensor] = None

    # FOR STRATIFICATION STACK, QUEUE (Same role for both)
    push_strength: Optional[torch.Tensor] = None
    pop_strength: Optional[torch.Tensor] = None
    enqueue_strength: Optional[torch.Tensor] = None
    dequeue_strength: Optional[torch.Tensor] = None

    # SHARED IN STRATIFICATION MODELS
    value_vector: Optional[torch.Tensor] = None  # (B,1,D)

    # FOR STRATIFICATION STACK, QUEUE
    top_push_strength: Optional[torch.Tensor] = None
    top_pop_strength: Optional[torch.Tensor] = None
    bot_push_strength: Optional[torch.Tensor] = None
    bot_pop_strength: Optional[torch.Tensor] = None

    # FOR SUPERPOSITION DEQUE
    # probabilities: (B,5) shared with stack/queue


def read_memory(mem_state: MemoryState) -> torch.Tensor:
    if mem_state.kind == "stack":
        from models.datastructure.stack_implementation import read_stack

        # Ensure strengths exist for stratification before calling read_stack.
        if mem_state.scheme == "stratification" and mem_state.strengths is None:
            B, S, _ = mem_state.buf.shape
            mem_state = MemoryState(
                buf=mem_state.buf,
                strengths=torch.zeros(B, S, device=mem_state.buf.device, dtype=mem_state.buf.dtype),
                kind=mem_state.kind,
                scheme=mem_state.scheme,
            )

        return read_stack(mem_state.as_stack(), mem_state.scheme)

    if mem_state.kind == "queue":
        queue_state = mem_state.as_queue()
        if mem_state.scheme == "stratification" and mem_state.strengths is None:
            B, S, _ = mem_state.buf.shape
            queue_state = QueueState(
                elements=mem_state.buf,
                strengths=torch.zeros(B, S, device=mem_state.buf.device, dtype=mem_state.buf.dtype),
            )
        return read_queue(queue_state, mem_state.scheme)

    if mem_state.kind == "deque":
        deque_state = mem_state.as_deque()
        if mem_state.scheme == "superposition":           
            return read_superposition_deque(deque_state)
        if mem_state.scheme == "stratification":
            if deque_state.strengths is None:
                B, L, _ = mem_state.buf.shape
                deque_state = DequeState(
                    elements=mem_state.buf,
                    strengths=torch.zeros(B, L, device=mem_state.buf.device, dtype=mem_state.buf.dtype),
                )
            return read_stratification_deque(deque_state)
        raise NotImplementedError(f"Memory read scheme '{mem_state.scheme}' is not implemented for deque.")


    raise NotImplementedError(f"Datastructure {mem_state.kind} is not implemented yet.")



def _to_stack_control(base_ctrl: MemoryControl) -> StackControl:
    return StackControl(
        probabilities=base_ctrl.probabilities,
        push_strength=base_ctrl.push_strength,
        pop_strength=base_ctrl.pop_strength,
        value_vector=base_ctrl.value_vector,
    )


def _to_queue_control(base_ctrl: MemoryControl) -> QueueControl:
    enqueue_strength = base_ctrl.enqueue_strength if base_ctrl.enqueue_strength is not None else base_ctrl.push_strength
    dequeue_strength = base_ctrl.dequeue_strength if base_ctrl.dequeue_strength is not None else base_ctrl.pop_strength
    return QueueControl(
        probabilities=base_ctrl.probabilities,
        enqueue_strength=enqueue_strength,
        dequeue_strength=dequeue_strength,
        value_vector=base_ctrl.value_vector,
    )

def _to_deque_control(base_ctrl: MemoryControl) -> DequeControl:
    return DequeControl(
        probabilities=base_ctrl.probabilities,
        top_push_strength=base_ctrl.top_push_strength,
        top_pop_strength=base_ctrl.top_pop_strength,
        bot_push_strength=base_ctrl.bot_push_strength,
        bot_pop_strength=base_ctrl.bot_pop_strength,
        value_vector=base_ctrl.value_vector,
    )



def memory_update(mem_state, ctrl: MemoryControl, kind: str, scheme: str):
    """Dispatch memory update by kind/scheme."""
    assert mem_state.kind == kind and mem_state.scheme == scheme, "MemoryState kind/scheme mismatch"
    if kind == "stack":
        stack_state = mem_state.as_stack()
        stack_ctrl = _to_stack_control(ctrl)
        if scheme == "superposition":
            new_stack = superposition_stack_update(stack_state, stack_ctrl)
        elif scheme == "stratification":
            new_stack = stratification_stack_update(stack_state, stack_ctrl)
        else:
            raise NotImplementedError(f"Memory update scheme '{scheme}' is not implemented for kind '{kind}'.")
        return MemoryState(
            buf=new_stack.elements,
            strengths=new_stack.strengths,
            kind=kind,
            scheme=scheme
        )

    if kind == "queue":
        queue_state = mem_state.as_queue()
        if queue_state.strengths is None and scheme == "stratification":
            B, S, _ = queue_state.elements.shape
            queue_state = QueueState(
                elements=queue_state.elements,
                strengths=torch.zeros(B, S, device=queue_state.elements.device, dtype=queue_state.elements.dtype),
            )
        q_ctrl = _to_queue_control(ctrl)
        if scheme == "superposition":
            new_queue = superposition_queue_update(queue_state, q_ctrl)
        elif scheme == "stratification":
            new_queue = stratification_queue_update(queue_state, q_ctrl)
        else:
            raise NotImplementedError(f"Memory update scheme '{scheme}' is not implemented for kind '{kind}'.")

        assert isinstance(new_queue, QueueState), "Queue update must return QueueState"
        return MemoryState(
            buf=new_queue.elements,
            strengths=new_queue.strengths,
            kind=kind,
            scheme=scheme,
        )

    if kind == "deque":
        deque_state = mem_state.as_deque()
        if scheme == "superposition":
            d_ctrl = _to_deque_control(ctrl)
            assert d_ctrl.probabilities is not None, "superposition deque requires probabilities"
            new_deque = superposition_deque_update(deque_state, d_ctrl)
        elif scheme == "stratification":
            if deque_state.strengths is None:
                B, L, _ = deque_state.elements.shape
                deque_state = DequeState(
                    elements=deque_state.elements,
                    strengths=torch.zeros(B, L, device=deque_state.elements.device, dtype=deque_state.elements.dtype),
                )
            d_ctrl = _to_deque_control(ctrl)
            new_deque = stratification_deque_update(deque_state, d_ctrl)
        else:
            raise NotImplementedError(f"Memory update scheme '{scheme}' is not implemented for kind '{kind}'.")
        return MemoryState(
            buf=new_deque.elements,
            strengths=new_deque.strengths,
            kind=kind,
            scheme=scheme,
        )

    raise NotImplementedError(f"Memory update for kind '{kind}' is not implemented.")
