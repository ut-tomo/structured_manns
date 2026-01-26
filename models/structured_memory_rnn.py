from dataclasses import dataclass
from typing import Any, Mapping, Optional, Union, Callable

import torch
from torch import nn
from torch.nn import functional as F

from models import rnn_core
from models.activation import Sigmoid, Softmax, Activation, Mode
from models.datastructure.utils import MemoryState, MemoryControl, read_memory, memory_update

# [mem State, Inner RNN State]
_memRnnState = tuple[Union[torch.Tensor, MemoryState], Union[torch.Tensor, tuple[torch.Tensor, ...]]]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_NUM_OPERATIONS = 3 # POP, PUSH, NO_OP / ENQUEUE, DEQUEUE, NO_OP. Deque needs to be handled separately.
_NUM_DEQUE_OPERATIONS = 5 # TOP_PUSH, TOP_POP, BOT_PUSH, BOT_POP, NO_OP
_HO_RANK = 64 # Hyperparameter for high-order decision making, used in high-order action neurons.

@dataclass
class ControllerOutput:
    action_logits: torch.Tensor
    control: MemoryControl
    extras: Optional[Mapping[str, Any]] = None


class BaseMemoryController(nn.Module):
    def forward(self, *args, **kwargs) -> ControllerOutput:
        raise NotImplementedError


class ActionLogits(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        mem_dim: int,
        rank: int,
        use_high_order: bool = False
    ):
        super().__init__()
        self.use_high_order = use_high_order

        self.lin = nn.ModuleDict(
            {
            "sq_super": nn.LazyLinear(_NUM_OPERATIONS),
            "sq_strat": nn.LazyLinear(2),
            "dq_super": nn.LazyLinear(_NUM_DEQUE_OPERATIONS),
            "dq_strat": nn.LazyLinear(4),
        }
        )
        self.ho = nn.ModuleDict()
        if self.use_high_order:
            for op_kind, lin_layer in self.lin.items():
                out_dim = lin_layer.out_features
                self.ho[op_kind] = self._build_cp_block(hidden_size, mem_dim, rank, out_dim)

    def _build_cp_block(
        self,
        hidden_size: int,
        mem_dim: int,
        rank: int,
        out_dim: int
    ) -> nn.ModuleDict:
        
        block = nn.ModuleDict(
            {
            "H": nn.Linear(hidden_size, rank, bias=False),
            "R": nn.Linear(mem_dim, rank, bias=False),
            "X": nn.LazyLinear(rank, bias=False),
            "Out": nn.Linear(rank, out_dim, bias=True),
            "Skip": nn.Linear(hidden_size, out_dim, bias=False),
        }
        )
        nn.init.xavier_uniform_(block["H"].weight, gain=0.1)
        nn.init.xavier_uniform_(block["R"].weight, gain=0.1)
        nn.init.zeros_(block["Out"].weight)
        nn.init.zeros_(block["Out"].bias)
        nn.init.xavier_uniform_(block["Skip"].weight)
        return block

    def forward(
        self,
        op_kind: str,
        h_prev: torch.Tensor,
        h_new: torch.Tensor,
        inputs: torch.Tensor,
        mem_read: torch.Tensor,
    ) -> torch.Tensor:
        
        if self.use_high_order:
            block = self.ho[op_kind]
            fused = block["H"](h_prev) * block["R"](mem_read) * block["X"](inputs)
            return block["Out"](fused) + block["Skip"](h_new)
        return self.lin[op_kind](h_new)

class StackQueueSupController(BaseMemoryController):
    def forward(
        self,
        h_prev: torch.Tensor,
        h_new: torch.Tensor,
        write_value: torch.Tensor,
        inputs: torch.Tensor,
        mem_read: torch.Tensor,
        *,
        action_logits: Callable[[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        tau: Optional[float] = None,
        activation: Optional[Activation] = None,
        mode: Optional[Mode] = None,
    ) -> ControllerOutput:
        
        logits = action_logits("sq_super", h_prev, h_new, inputs, mem_read)
        ctrl = MemoryControl(probabilities=None, value_vector=write_value)
        return ControllerOutput(action_logits=logits, control=ctrl)

class StackQueueStratController(BaseMemoryController):
    def __init__(
        self,
        sigmoid: Sigmoid
    ):
        super().__init__()
        self._sigmoid = sigmoid

    def forward(
        self,
        h_prev: torch.Tensor,
        h_new: torch.Tensor,
        write_value: torch.Tensor,
        inputs: torch.Tensor,
        mem_read: torch.Tensor,
        *,
        action_logits: Callable[[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        tau: Optional[float] = None,
        activation: Optional[Activation] = None,
        mode: Optional[Mode] = None,
    ) -> ControllerOutput:
        
        strat_logits = action_logits("sq_strat", h_prev, h_new, inputs, mem_read)
        push_strength = self._sigmoid(strat_logits[:, :1], tau=tau, activation=activation, mode=mode)
        pop_strength = self._sigmoid(strat_logits[:, 1:], tau=tau, activation=activation, mode=mode)
        ctrl = MemoryControl(
            probabilities=None,
            push_strength=push_strength,
            pop_strength=pop_strength,
            value_vector=write_value,
        )
        return ControllerOutput(action_logits=strat_logits, control=ctrl)

class DequeSupController(BaseMemoryController):
    def forward(
        self,
        h_prev: torch.Tensor,
        h_new: torch.Tensor,
        write_value: torch.Tensor,
        inputs: torch.Tensor,
        mem_read: torch.Tensor,
        *,
        action_logits: Callable[[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        tau: Optional[float] = None,
        activation: Optional[Activation] = None,
        mode: Optional[Mode] = None,
    ) -> ControllerOutput:
        
        logits = action_logits("dq_super", h_prev, h_new, inputs, mem_read)
        ctrl = MemoryControl(probabilities=None, value_vector=write_value)
        return ControllerOutput(action_logits=logits, control=ctrl)

class DequeStratController(BaseMemoryController):
    def __init__(
        self,
        sigmoid: Sigmoid
    ):
        super().__init__()
        self._sigmoid = sigmoid

    def forward(
        self,
        h_prev: torch.Tensor,
        h_new: torch.Tensor,
        write_value: torch.Tensor,
        inputs: torch.Tensor,
        mem_read: torch.Tensor,
        *,
        action_logits: Callable[[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        tau: Optional[float] = None,
        activation: Optional[Activation] = None,
        mode: Optional[Mode] = None,
    ) -> ControllerOutput:
        
        strat_logits = action_logits("dq_strat", h_prev, h_new, inputs, mem_read)
        top_push = self._sigmoid(strat_logits[:, 0:1], tau=tau, activation=activation, mode=mode)
        top_pop = self._sigmoid(strat_logits[:, 1:2], tau=tau, activation=activation, mode=mode)
        bot_push = self._sigmoid(strat_logits[:, 2:3], tau=tau, activation=activation, mode=mode)
        bot_pop = self._sigmoid(strat_logits[:, 3:4], tau=tau, activation=activation, mode=mode)
        ctrl = MemoryControl(
            value_vector=write_value,
            top_push_strength=top_push,
            top_pop_strength=top_pop,
            bot_push_strength=bot_push,
            bot_pop_strength=bot_pop,
        )
        return ControllerOutput(action_logits=strat_logits, control=ctrl)


class Structured_MemoryRNN_Core(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        output_size: int,
        vocab_size: int,
        inner_core = "vanilla_rnn",
        mem_size: int = 500,
        mem_emb_dim: int = 8,
        datastructure: str = "stack",
        memory_update_scheme: str = "superposition",
        high_order_decision: bool = False,
        action_activation: Activation = "default",
        action_mode: Mode = "none",
        action_tau: float = 1.0,
    ):
        super(Structured_MemoryRNN_Core, self).__init__()

        inner_core_options = {
            "vanilla_rnn": ("rnn", rnn_core.VanillaRNNCore),
            "rnn": ("rnn", rnn_core.VanillaRNNCore),
            "mrnn": ("rnn", rnn_core.MRNNCore),
            "vanilla_lstm": ("lstm", rnn_core.VanillaLSTMCore),
            "lstm": ("lstm", rnn_core.VanillaLSTMCore),
            "mlstm": ("lstm", rnn_core.MLSTMCore),
        }
        assert inner_core in inner_core_options, "inner core must be one of 'vanilla_rnn', 'vanilla_lstm', 'mrnn', 'mlstm', 'rnn', or 'lstm'"
        assert datastructure in ["stack", "queue", "deque"], "datastructure must be 'stack', 'queue' or 'deque'"
        assert memory_update_scheme in ["superposition", "stratification"], "memory_update_scheme must be 'superposition' or 'stratification'"


        self.hidden_size = hidden_size
        self.output_size = output_size
        self.vocab_size = vocab_size
        self._core_type, core_cls = inner_core_options[inner_core]
        if self._core_type == "rnn":
            self.core = core_cls(hidden_size)
            self._lstm_cell = None
        else:
            self.core = None
            self._lstm_cell = core_cls(hidden_size)
        self._mem_size = mem_size
        self.mem_emb_dim = mem_emb_dim
        self._datastructure = datastructure
        self._memory_update_scheme = memory_update_scheme

        self._action_activation = action_activation
        self._action_mode = action_mode
        self._action_tau = action_tau
        self._softmax_dim = -1

        self._sigmoid = Sigmoid(
            activation=self._action_activation,
            mode=self._action_mode,
            tau=self._action_tau,
        )
        self.softmax = Softmax(
            activation=self._action_activation,
            mode=self._action_mode,
            tau=self._action_tau,
            dim=-1,
        )

        self.W_n = nn.LazyLinear(mem_emb_dim)
        self.W_sh = nn.LazyLinear(hidden_size, bias=False)

        self.high_order_decision = high_order_decision
        self.action_logits = ActionLogits(
            hidden_size=hidden_size,
            mem_dim=mem_emb_dim,
            rank=_HO_RANK,
            use_high_order=self.high_order_decision,
        )

        if self._datastructure == "deque":
            self.W_deque_read = nn.LazyLinear(mem_emb_dim)


        self._superposition_controller = None
        self._stratification_controller = None
        self._deque_superposition_controller = None
        self._deque_stratification_controller = None
        self._setup_controller()

    def _setup_controller(self) -> None:
        if self._memory_update_scheme == "superposition":
            if self._datastructure == "deque":
                self._deque_superposition_controller = DequeSupController()
            else:
                self._superposition_controller = StackQueueSupController()
            return
        if self._datastructure == "deque":
            self._deque_stratification_controller = DequeStratController(self._sigmoid)
        else:
            self._stratification_controller = StackQueueStratController(self._sigmoid)

    def _param_device(self):
        return next(self.parameters()).device

    def _extract_h(
        self,
        state: Union[torch.Tensor, tuple[torch.Tensor, ...]]
    ) -> torch.Tensor:
        
        # Extracts hid state from LSTM core
        # Enables same handling for RNN and LSTM cores
        return state[0] if isinstance(state, tuple) else state

    def __init__hidden(self, batch_size: int) -> torch.Tensor:
        dev = self._param_device()
        if (self._core_type == "rnn"):
            return torch.zeros(batch_size, self.hidden_size, device=dev)
        else:
            return (torch.zeros(batch_size, self.hidden_size, device=dev),
                torch.zeros(batch_size, self.hidden_size, device=dev))

    def _resolve_action_activation(self, activation: Optional[str]) -> Activation:
        if activation is None:
            return self._action_activation
        alias = {"softmax": "default", "gumbel-softmax": "gumbel"}
        resolved = alias.get(activation, activation)
        if resolved not in ("default", "with_temperature", "gumbel"):
            raise ValueError(f"Unknown activation: {activation}")
        return resolved  # type: ignore[return-value]


    def action_probs(
        self,
        logits: torch.Tensor,
        tau: Optional[float] = None,
        activation: Optional[Activation] = None,
        mode: Optional[Mode] = None,
    ) -> torch.Tensor:
        
        return self.softmax(logits, tau=tau, activation=activation, mode=mode)

    # Unable to use in deque models
    def hard_action(self, logits: torch.Tensor):
        idx = torch.argmax(logits, dim=-1)
        return F.one_hot(idx, num_classes=logits.size(-1)).to(dtype=logits.dtype)

    def get_op_probs(
        self,
        logits: torch.Tensor,
        hard_operation: bool,
        tau: Optional[float],
        activation: Optional[Activation],
        mode: Optional[Mode],
    ) -> torch.Tensor:
        
        if hard_operation:
            return self.hard_action(logits)
        return self.action_probs(logits, tau, activation, mode)

    def _action_neuron(
        self,
        h_prev: torch.Tensor,
        h_new: torch.Tensor,
        write_value: torch.Tensor,
        inputs: torch.Tensor,
        mem_read: torch.Tensor,
        tau: Optional[float] = None,
        activation: Optional[Activation] = None,
        mode: Optional[Mode] = None,
    ) -> ControllerOutput:
        
        if self._memory_update_scheme == "superposition":
            if self._datastructure == "deque":
                assert self._deque_superposition_controller is not None
                return self._deque_superposition_controller(
                    h_prev = h_prev,
                    h_new = h_new,
                    write_value = write_value,
                    inputs = inputs,
                    mem_read = mem_read,
                    action_logits=self.action_logits,
                    tau=tau,
                    activation=activation,
                    mode=mode,
                )

            assert self._superposition_controller is not None
            return self._superposition_controller(
                h_prev= h_prev,
                h_new= h_new,
                write_value= write_value,
                inputs= inputs,
                mem_read= mem_read,
                action_logits=self.action_logits,
                tau=tau,
                activation=activation,
                mode=mode,
            )
        if self._datastructure == "deque":
            assert self._deque_stratification_controller is not None
            return self._deque_stratification_controller(
                h_prev= h_prev,
                h_new= h_new,
                write_value= write_value,
                inputs= inputs,
                mem_read= mem_read,
                action_logits=self.action_logits,
                tau=tau,
                activation=activation,
                mode=mode,
            )
        assert self._stratification_controller is not None
        # Stratification Stack/Queue
        return self._stratification_controller(
            h_prev= h_prev,
            h_new= h_new,
            write_value= write_value,
            inputs= inputs,
            mem_read= mem_read,
            action_logits=self.action_logits,
            tau=tau,
            activation=activation,
            mode=mode,
        )

        # Combines memory read with previous core state and feeds into rnn core.
    def _ctrl_update(
        self,
        inputs: torch.Tensor,
        mem_read: torch.Tensor,
        prev_core_state: torch.Tensor
    ):
        if self._core_type == "rnn":
            h_tilde = prev_core_state + self.W_sh(mem_read)
            h_new, _ = self.core(inputs, h_tilde)
            core_new_state = h_new
        else:
            h_prev, c_prev = prev_core_state
            h_tilde = h_prev + self.W_sh(mem_read)
            h_new, (_, c_new) = self._lstm_cell(inputs, (h_tilde, c_prev))
            core_new_state = (h_new, c_new)
        return core_new_state

    def forward(
        self, 
        inputs: torch.Tensor, 
        prev_state: _memRnnState,
        activation: Optional[Activation] = None,
        tau: Optional[float] = None,
        hard_operation: bool = False,
        *,
        activation_mode: Optional[Mode] = None,
    ) -> tuple[torch.Tensor, _memRnnState]:
        
        mem_raw, old_core_state = prev_state
        if isinstance(mem_raw, MemoryState):
            mem_state = mem_raw
        else:
            mem_state = MemoryState(
                buf=mem_raw,
                strengths=None,
                kind=self._datastructure,
                scheme=self._memory_update_scheme,
            )
        if (
            self._memory_update_scheme == "stratification"
            and mem_state.strengths is None
        ):
            B, S, _ = mem_state.buf.shape
            mem_state = MemoryState(
                buf=mem_state.buf,
                strengths=torch.zeros(B, S, device=mem_state.buf.device, dtype=mem_state.buf.dtype),
                kind=mem_state.kind,
                scheme=mem_state.scheme,
            )
        mem = mem_state.buf

        batch_size = mem.size(0)
        
        assert mem.shape == (
            batch_size,
            self._mem_size,
            self.mem_emb_dim,
        ), "mem shape must be (batch_size, mem_size, mem_emb_dim)"


        mem_read_out = read_memory(mem_state)
        if self._datastructure == "deque":
            assert isinstance(mem_read_out, tuple), "Deque read should return (r_top, r_bot)"
            r_top, r_bot = mem_read_out
            mem_cat = torch.cat([r_top, r_bot], dim=-1)
            mem_read = self.W_deque_read(mem_cat)
            core_new_state = self._ctrl_update(inputs, mem_read, old_core_state)

        else:
            mem_read = mem_read_out
            core_new_state = self._ctrl_update(inputs, mem_read, old_core_state)

        h_new = self._extract_h(core_new_state)
        write_value = torch.tanh(self.W_n(h_new)).view(batch_size, 1, self.mem_emb_dim)

        # Action Probs = f(W*h_new)
        # If High Order, Action Probs ~ f(W * h_prev + mem_read * input) by CP decomposition
        action_neuron_out = self._action_neuron(
                                                h_prev = self._extract_h(old_core_state),
                                                h_new = h_new,
                                                write_value =write_value,
                                                inputs=inputs,
                                                mem_read=mem_read,   
                                                tau=tau,
                                                activation=activation,
                                                mode=activation_mode,
                                            )
        action_logits = action_neuron_out.action_logits
        ctrl = action_neuron_out.control
        if ctrl.value_vector is None:
            ctrl.value_vector = write_value

        if self._memory_update_scheme == "superposition":
            action_probs = self.get_op_probs(
                action_logits,
                hard_operation,
                tau,
                activation,
                activation_mode,
            )
            ctrl.probabilities = action_probs

        new_mem_state = memory_update(
            mem_state=mem_state,
            ctrl=ctrl,
            kind=self._datastructure,
            scheme=self._memory_update_scheme,
        )

        # Preserve structured state if the caller provided MemoryState or stratification needs strengths.
        if (
            isinstance(mem_raw, MemoryState)
            or self._memory_update_scheme == "stratification"
        ):
            new_mem_out = new_mem_state
        else:
            new_mem_out = new_mem_state.buf

        return action_logits, (new_mem_out, core_new_state)

    def initial_state(
        self,
        batch_size: int,
        input_length: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> _memRnnState:

        if device is None:
            device = self._param_device()
        core_state = self.__init__hidden(batch_size)


        if input_length is not None:
            del input_length
        mem = torch.zeros(
            (batch_size, self._mem_size, self.mem_emb_dim), device=device
        )
        return mem, core_state

    def initial_state_structured(
        self,
        batch_size: int,
        input_length: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> _memRnnState:

        mem_tensor, core_state = self.initial_state(batch_size, input_length=input_length, device=device)
        if isinstance(mem_tensor, MemoryState):
            mem_state = mem_tensor
        else:
            strengths = None
            if self._memory_update_scheme == "stratification":
                strengths = torch.zeros(
                    batch_size, self._mem_size, device=mem_tensor.device, dtype=mem_tensor.dtype
                )

            mem_state = MemoryState(
                buf=mem_tensor,
                strengths=strengths,
                kind=self._datastructure,
                scheme=self._memory_update_scheme,
            )

        if (
            self._memory_update_scheme == "stratification"
            and mem_state.strengths is None
        ):
            strengths = torch.zeros(
                batch_size, self._mem_size, device=mem_state.buf.device, dtype=mem_state.buf.dtype
            )
            mem_state.strengths = strengths
        return mem_state, core_state
