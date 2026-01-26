import torch
import torch.nn.functional as F
from typing import Optional, Literal
from dataclasses import dataclass 


Activation = Literal["default", "with_temperature", "gumbel"]
Mode = Literal["none", "straight_through"]

def _sample_gumbel(shape, device, dtype, eps: float, generator: Optional[torch.Generator]):
    """ g = -log(-log(U)), U~Uniform(0,1) """
    u = torch.rand(shape, device=device, dtype=dtype, generator=generator)
    u = u.clamp(min=eps, max=1.0 - eps)
    return -torch.log(-torch.log(u))


def _straight_through(hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
    return hard + (soft - soft.detach())

@dataclass
class Sigmoid:
    """
    Used for binary style gating.
    Note: This function is same as Softmax but for two classes.
    """ 
    activation: Activation = "default"
    mode: Mode = "none"
    tau: float = 1.0
    threshold: float = 0.5
    eps: float = 1e-10
    generator: Optional[torch.Generator] = None

    def __call__(
        self,
        alpha: torch.Tensor,
        tau: Optional[float] = None,
        activation: Optional[Activation] = None,
        mode: Optional[Mode] = None,
    ) -> torch.Tensor:
        
        t = self.tau if tau is None else float(tau)
        t = max(t, self.eps)

        act = self.activation if activation is None else activation
        m = self.mode if mode is None else mode

        if act == "default":
            soft = torch.sigmoid(alpha)
        elif act == "with_temperature":
            soft = torch.sigmoid(alpha / t)
        elif act == "gumbel":
            # Gumbel-Sigmoid / Binary Concrete:
            # y = sigmoid((alpha + (g1-g0))/tau)
            g1 = _sample_gumbel(alpha.shape, alpha.device, alpha.dtype, self.eps, self.generator)
            g0 = _sample_gumbel(alpha.shape, alpha.device, alpha.dtype, self.eps, self.generator)
            logistic_noise = g1 - g0
            soft = torch.sigmoid((alpha + logistic_noise) / t)
        else:
            raise ValueError(f"Unknown activation: {act}")

        if m == "none":
            return soft
        if m == "straight_through":
            hard = (soft > self.threshold).to(dtype=soft.dtype)
            return _straight_through(hard, soft)

        raise ValueError(f"Unknown mode: {m}")

@dataclass
class Softmax:
    activation: Activation = "default"
    mode: Mode = "none"
    tau: float = 1.0
    dim: int = -1
    eps: float = 1e-10
    generator: Optional[torch.Generator] = None

    def __call__(
        self,
        logits: torch.Tensor,
        tau: Optional[float] = None,
        activation: Optional[Activation] = None,
        mode: Optional[Mode] = None,
    ) -> torch.Tensor:
        
        t = self.tau if tau is None else float(tau)
        t = max(t, self.eps)

        act = self.activation if activation is None else activation
        m = self.mode if mode is None else mode

        if act == "default":
            soft = F.softmax(logits, dim=self.dim)
        elif act == "with_temperature":
            soft = F.softmax(logits / t, dim=self.dim)
        elif act == "gumbel":
            # gumbel-softmax = softmax((logits + g)/tau)
            g = _sample_gumbel(logits.shape, logits.device, logits.dtype, self.eps, self.generator)
            soft = F.softmax((logits + g) / t, dim=self.dim)
        else:
            raise ValueError(f"Unknown activation: {act}")

        if m == "none":
            return soft
        if m == "straight_through":
            idx = soft.argmax(dim=self.dim)
            hard = F.one_hot(idx, num_classes=logits.size(self.dim)).to(dtype=soft.dtype)
            return _straight_through(hard, soft)

        raise ValueError(f"Unknown mode: {m}")

