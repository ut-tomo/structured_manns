from typing import Optional, Tuple

import torch
from torch import nn


class VanillaRNNCore(nn.Module):
    def __init__(
        self,
        hidden_size: int
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.input_w = nn.LazyLinear(hidden_size)
        self.hidden_w = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        inputs: torch.Tensor,
        state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        preactivations = self.input_w(inputs) + self.hidden_w(state)
        new_state = torch.tanh(preactivations)
        return new_state, new_state

    def initial_state(
        self,
        batch_size: int,
        input_length: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        
        del input_length
        return torch.zeros(batch_size, self.hidden_size, device=device)


class VanillaLSTMCore(nn.Module):
    def __init__(
        self,
        hidden_size: int
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.input_w = nn.LazyLinear(4 * hidden_size)
        self.hidden_w = nn.Linear(hidden_size, 4 * hidden_size)

    def forward(
        self,
        inputs: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        
        hidden, cell = state
        gates = self.input_w(inputs) + self.hidden_w(hidden)
        i, f, g, o = gates.chunk(4, dim=-1)
        input_gate = torch.sigmoid(i)
        forget_gate = torch.sigmoid(f)
        cell_candidate = torch.tanh(g)
        output_gate = torch.sigmoid(o)
        new_cell = forget_gate * cell + input_gate * cell_candidate
        new_hidden = output_gate * torch.tanh(new_cell)
        return new_hidden, (new_hidden, new_cell)

    def initial_state(
        self,
        batch_size: int,
        input_length: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        del input_length
        zeros = torch.zeros(batch_size, self.hidden_size, device=device)
        return zeros, zeros



# High Order RNN Cores
class MRNNCore(nn.Module):
    def __init__(
        self,
        hidden_size: int,            # z
        m_size: Optional[int] = None # m (paper often sets m ~ z)
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.m_size = hidden_size if m_size is None else m_size

        self.W_mx = nn.LazyLinear(self.m_size)
        self.W_mh = nn.Linear(hidden_size, self.m_size)

        self.W_hm = nn.Linear(self.m_size, hidden_size) 
        self.W_hx = nn.LazyLinear(hidden_size)

        self.W_hx = nn.LazyLinear(hidden_size) 
        self.W_hm = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        inputs: torch.Tensor, 
        state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        m_t = self.W_mx(inputs) * self.W_mh(state) 
        h_t = torch.tanh(self.W_hx(inputs) + self.W_hm(m_t))

        return h_t, h_t

    def initial_state(
        self,
        batch_size: int,
        input_length: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        del input_length
        h0 = torch.zeros(batch_size, self.hidden_size, device=device)
        hbar0 = torch.zeros(batch_size, self.hidden_size, device=device)
        return h0, hbar0


class MLSTMCore(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        m_size: Optional[int] = None
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.m_size = hidden_size if m_size is None else m_size

        self.W_mx = nn.LazyLinear(self.m_size) 
        self.W_mh = nn.Linear(hidden_size, self.m_size) 

        self.W_hx = nn.LazyLinear(hidden_size) 
        self.W_hm = nn.Linear(self.m_size, hidden_size) 

        self.W_xi = nn.LazyLinear(hidden_size)
        self.W_xf = nn.LazyLinear(hidden_size)
        self.W_xo = nn.LazyLinear(hidden_size)

        self.W_mi = nn.Linear(self.m_size, hidden_size)
        self.W_mf = nn.Linear(self.m_size, hidden_size)
        self.W_mo = nn.Linear(self.m_size, hidden_size)

    def forward(
        self,
        inputs: torch.Tensor, 
        state: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h_prev, c_prev = state

        m_t = self.W_mx(inputs) * self.W_mh(h_prev) 

        hhat_t = self.W_hx(inputs) + self.W_hm(m_t) 
        i_t = torch.sigmoid(self.W_xi(inputs) + self.W_mi(m_t)) 
        o_t = torch.sigmoid(self.W_xo(inputs) + self.W_mo(m_t)) 
        f_t = torch.sigmoid(self.W_xf(inputs) + self.W_mf(m_t))

        c_t = f_t * c_prev + i_t * torch.tanh(hhat_t)
        h_t = torch.tanh(c_t) * o_t 

        return h_t, (h_t, c_t)

    def initial_state(
        self,
        batch_size: int,
        input_length: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del input_length
        h0 = torch.zeros(batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(batch_size, self.hidden_size, device=device)
        return h0, c0

