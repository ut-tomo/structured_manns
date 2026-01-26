import inspect
from typing import Any, Optional

import torch
from torch import nn
from torch.nn import functional as F

from tasks import task


class _ModelWithEmptyTargets(nn.Module):
    """
    Fill the output phase with dummy tokens
    
    Example
    task: copy_string (seq2seq task: [0101]->[0101])
        model input->[0101|xxxx]
    """
    def __init__(
        self,
        model: nn.Module,
        generalization_task: task.GeneralizationTask,
        single_output: bool = False
    ):
        
        super().__init__()
        self._model = model
        self._task = generalization_task
        self._single_output = single_output
        self._forward_params = inspect.signature(self._model.forward).parameters

    def _build_forward_kwargs(
        self,
        input_length: int,
        tau: Optional[float],
        hard_operation: Optional[bool]
    ) -> dict[str, Any]:
        
        kwargs: dict[str, Any] = {}
        if 'input_length' in self._forward_params:
            kwargs['input_length'] = input_length
        if tau is not None and 'tau' in self._forward_params:
            kwargs['tau'] = tau
        if hard_operation is not None and 'hard_operation' in self._forward_params:
            kwargs['hard_operation'] = hard_operation
        return kwargs

    def forward(
        self, x: torch.Tensor,
        tau: Optional[float] = None,
        hard_operation: Optional[bool] = None
    ) -> torch.Tensor:
        
        batch_size, input_length, input_size = x.shape
        output_length = self._task.output_length(input_length)
        final_input_size = input_size + 1

        extra_zeros_x = torch.zeros(
            (batch_size, input_length, final_input_size - input_size),
            device=x.device,
            dtype=x.dtype,
        )
        x = torch.cat([x, extra_zeros_x], dim=-1)

        output_tokens = torch.full(
            (batch_size, output_length),
            fill_value=input_size,
            device=x.device,
            dtype=torch.long,
        )
        output_tokens = F.one_hot(
            output_tokens, num_classes=final_input_size).type_as(x)
        final_input = torch.cat([x, output_tokens], dim=1)

        forward_kwargs = self._build_forward_kwargs(input_length, tau, hard_operation)
        output = self._model(final_input, **forward_kwargs)
        output = output[:, -output_length:]
        if self._single_output:
            output = torch.squeeze(output, dim=1)
        return output

class _ModelWithTargetsAsInput(nn.Module):
    def __init__(
        self,
        model: nn.Module
    ):
        super().__init__()
        self._model = model
        self._forward_params = inspect.signature(self._model.forward).parameters

    def _build_forward_kwargs(
        self,
        input_length: int,
        tau: Optional[float],
        hard_operation: Optional[bool]
    ) -> dict[str, Any]:
        
        kwargs: dict[str, Any] = {}
        if 'input_length' in self._forward_params:
            kwargs['input_length'] = input_length
        if tau is not None and 'tau' in self._forward_params:
            kwargs['tau'] = tau
        if hard_operation is not None and 'hard_operation' in self._forward_params:
            kwargs['hard_operation'] = hard_operation
        return kwargs

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        tau: Optional[float] = None,
        hard_operation: Optional[bool] = None
    ) -> torch.Tensor:
        
        batch_size, input_length, input_size = x.shape
        _, output_length, output_size = y.shape
        base = max(input_size, output_size)
        final_input_size = base + 1

        extra_zeros_x = torch.zeros(
            (batch_size, input_length, final_input_size - input_size),
            device=x.device,
            dtype=x.dtype,
        )
        x = torch.cat([x, extra_zeros_x], dim=-1)
        extra_zeros_y = torch.zeros(
            (batch_size, output_length, final_input_size - output_size),
            device=y.device,
            dtype=y.dtype,
        )
        y = torch.cat([y, extra_zeros_y], dim=-1)

        output_token = torch.full(
            (batch_size, 1),
            fill_value=base,
            device=x.device,
            dtype=torch.long,
        )
        output_token = F.one_hot(
            output_token, num_classes=final_input_size).type_as(x)
        final_input = torch.cat(
            [x, output_token, y], dim=1)

        forward_kwargs = self._build_forward_kwargs(input_length, tau, hard_operation)
        output = self._model(final_input, **forward_kwargs)

        return output[:, -output_length - 1:-1]


class _AutoregressiveWrapper(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        single_output: bool = False
    ):
        super().__init__()
        self._model = model
        self._single_output = single_output
        self._forward_params = inspect.signature(self._model.forward).parameters

    def _build_forward_kwargs(
        self,
        tau: Optional[float],
        hard_operation: Optional[bool]
    ) -> dict[str, Any]:
        
        kwargs: dict[str, Any] = {}
        if tau is not None and 'tau' in self._forward_params:
            kwargs['tau'] = tau
        if hard_operation is not None and 'hard_operation' in self._forward_params:
            kwargs['hard_operation'] = hard_operation
        return kwargs

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        sample: bool,
        tau: Optional[float] = None,
        hard_operation: Optional[bool] = None,
    ) -> torch.Tensor:
        
        output_length = 1 if len(y.shape) == 2 else y.shape[1]
        output_size = y.shape[-1]
        forward_kwargs = self._build_forward_kwargs(tau, hard_operation)
        if not sample or output_length == 1:
            output = self._model(x, y, **forward_kwargs)
        else:
            predictions = torch.zeros_like(y)
            previous = predictions.clone()
            for idx in range(output_length):
                logits = self._model(x, previous, **forward_kwargs)
                predictions[:, idx] = logits[:, idx]
                next_tokens = F.one_hot(
                    torch.argmax(predictions[:, idx], dim=-1),
                    num_classes=output_size).type_as(y)
                previous[:, idx] = next_tokens
            output = predictions

        if self._single_output:
            output = torch.squeeze(output, dim=1)
        return output


def make_model_with_empty_targets(
    model: nn.Module,
    generalization_task: task.GeneralizationTask,
    single_output: bool = False,
) -> nn.Module:
    return _ModelWithEmptyTargets(
        model, generalization_task, single_output)


def make_model_with_targets_as_input(
    model: nn.Module
) -> nn.Module:
    return _ModelWithTargetsAsInput(model)


def add_sampling_to_autoregressive_model(
    model: nn.Module,
    single_output: bool = False,
) -> nn.Module:
    return _AutoregressiveWrapper(model, single_output)



class TauScheduler:
    def __init__(
        self,
        start: float,
        end: float,
        total_steps: int,
        *,
        schedule: str = 'linear',
        eps: float = 1e-8,
    ) -> None:
        self.start = float(start)
        self.end = float(end)
        self.total_steps = max(int(total_steps), 1)
        self.eps = eps
        self._step = 0
        self.schedule = schedule.lower()
        if self.schedule not in ('linear', 'exponential'):
            raise ValueError(f"Unknown tau schedule: {schedule}")

    def __call__(self, step: Optional[int] = None) -> float:
        if step is None:
            step = self._step
            self._step += 1
        ratio = min(max(float(step), 0.0) / float(self.total_steps), 1.0)
        if self.schedule == 'linear':
            tau = self.start + (self.end - self.start) * ratio
        else:
            start = max(self.start, self.eps)
            end = max(self.end, self.eps)
            tau = start * (end / start) ** ratio
        return max(tau, self.eps)
