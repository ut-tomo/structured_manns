import dataclasses
import inspect
import random
from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch
import tqdm

from experiments import curriculum as curriculum_lib
from experiments import evaluation
from tasks import task as task_lib


_LossMetrics = Optional[Mapping[str, torch.Tensor]]
_LossFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, _LossMetrics]]
_AccuracyFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
_TauScheduler = Callable[[Optional[int]], float]


@dataclasses.dataclass
class TrainingConfig:

    seed: int
    model_init_seed: int
    training_steps: int
    log_frequency: int

    task: task_lib.GeneralizationTask
    length_curriculum: curriculum_lib.Curriculum
    batch_size: int

    model: torch.nn.Module
    loss_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, _LossMetrics]]
    learning_rate: float
    tau_scheduler: Optional[_TauScheduler] = None
    test_model: Optional[torch.nn.Module] = None
    max_grad_norm: float = 1.
    is_autoregressive: bool = False

    compute_full_range_test: bool = False
    range_test_total_batch_size: int = 512
    range_test_sub_batch_size: int = 64
    max_range_test_length: int = 100
    min_range_test_length: int = 1

    accuracy_fn: Optional[Callable[[torch.Tensor, torch.Tensor],
        torch.Tensor]] = None
    
    # Early stopping parameters
    early_stopping_loss: Optional[float] = None  # Stop if loss falls below this threshold
    early_stopping_consecutive: int = 10  # Stop if loss < threshold for this many consecutive log intervals
    early_stopping_patience: Optional[int] = None  # Stop if no improvement for this many log intervals
    early_stopping_min_steps: int = 5000  # Minimum steps before early stopping can occur



class TrainingWorker:

    def __init__(
        self,
        training_params: TrainingConfig,
        use_tqdm: bool = False,
        device: Optional[torch.device] = None
    ):
        self._training_params = training_params
        self._use_tqdm = use_tqdm
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._device = device

    def run(
        self,
    ) -> tuple[list[Mapping[str, Any]], Optional[list[Mapping[str, Any]]],torch.nn.Module]:
        
        training_params = self._training_params

        random.seed(training_params.seed)
        np.random.seed(training_params.seed)
        torch.manual_seed(training_params.seed)  # Use training seed for training randomness
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(training_params.seed)
        
        # Ensure deterministic behavior
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        results = []
        model = training_params.model.to(self._device)
        model.train()
        task = training_params.task
        length_curriculum = training_params.length_curriculum
        try:
            forward_params = inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            forward_params = {}
        supports_tau = 'tau' in forward_params
        tau_scheduler = training_params.tau_scheduler

        optimizer = torch.optim.Adam(model.parameters(),
            lr=training_params.learning_rate)

        steps = range(training_params.training_steps + 1)
        if self._use_tqdm:
            steps = tqdm.tqdm(steps)
        
        # Early stopping tracking
        best_loss = float('inf')
        steps_without_improvement = 0
        consecutive_low_loss_count = 0
        
        for step in steps:
            length = length_curriculum.sample_sequence_length(step)
            train_batch = task.sample_batch(None, length=length, batch_size=training_params.batch_size)
            inputs = train_batch['input'].to(self._device)
            targets = train_batch['output'].to(self._device)

            optimizer.zero_grad()
            tau = tau_scheduler(step) if tau_scheduler is not None and supports_tau else None
            model_kwargs = {}
            if tau is not None:
                model_kwargs['tau'] = tau
            if training_params.is_autoregressive:
                outputs = model(inputs, targets, sample=False, **model_kwargs)
            else:
                outputs = model(inputs, **model_kwargs)


            loss, loss_metrics = training_params.loss_fn(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                training_params.max_grad_norm)
            optimizer.step()

            accuracy = None
            if training_params.accuracy_fn is not None:
                with torch.no_grad():
                    accuracy = training_params.accuracy_fn(outputs, targets)

            if training_params.log_frequency > 0 and step % training_params.log_frequency == 0:
                log_data = {
                    "step": step,
                    "train_length": length,
                    "train_loss": float(loss.detach().cpu().item()),
                }
                if accuracy is not None:
                    log_data["train_accuracy"] = float(accuracy.detach().cpu().item())
                if tau is not None:
                    log_data["tau"] = float(tau)
                if loss_metrics is not None:
                    for key, value in loss_metrics.items():
                        log_data[".".join(["train_metrics", key])] = value.detach().cpu().numpy()
                        # Print log data
                log_parts: list[str] = [
                    f"step={log_data['step']}",
                    f"length={log_data['train_length']}",
                    f"train_loss={log_data['train_loss']:.6f}",
                ]
                if "train_accuracy" in log_data:
                    log_parts.append(f"train_accuracy={log_data['train_accuracy']:.6f}")
                if "tau" in log_data:
                    log_parts.append(f"tau={log_data['tau']:.6f}")
                metric_parts = []
                for key, value in log_data.items():
                    if key in ("step", "train_length", "train_loss", "train_accuracy", "tau"):
                        continue
                    arr = np.asarray(value)
                    if arr.size == 1:
                        metric_parts.append(f"{key}={float(arr.squeeze())}")
                    else:
                        metric_parts.append(f"{key}={arr.tolist()}")
                if metric_parts:
                    log_parts.append("metrics={" + ", ".join(metric_parts) + "}")
                print("[TRAIN] " + " | ".join(log_parts), flush=True)
                results.append(log_data)
                
                # Early stopping checks
                current_loss = log_data['train_loss']
                
                # Check if loss improved (for patience-based stopping)
                if current_loss < best_loss - 1e-6:
                    best_loss = current_loss
                    steps_without_improvement = 0
                else:
                    steps_without_improvement += 1
                
                # Check consecutive low loss count
                if (training_params.early_stopping_loss is not None and 
                    current_loss < training_params.early_stopping_loss):
                    consecutive_low_loss_count += 1
                else:
                    consecutive_low_loss_count = 0
                
                # Early stopping by consecutive low loss
                if (training_params.early_stopping_loss is not None and
                    consecutive_low_loss_count >= training_params.early_stopping_consecutive and
                    step >= training_params.early_stopping_min_steps):
                    print(f"[EARLY STOP] Loss < {training_params.early_stopping_loss:.8f} for {training_params.early_stopping_consecutive} consecutive log intervals at step {step} (loss={current_loss:.8f})", flush=True)
                    break
                
                # Early stopping by patience
                if (training_params.early_stopping_patience is not None and
                    steps_without_improvement >= training_params.early_stopping_patience and
                    step >= training_params.early_stopping_min_steps):
                    print(f"[EARLY STOP] No improvement for {training_params.early_stopping_patience} log intervals at step {step} (best_loss={best_loss:.8f})", flush=True)
                    break

        eval_results = None
        if training_params.compute_full_range_test:
            eval_params = evaluation.EvaluationParams(
                model=training_params.test_model or model,
                accuracy_fn=training_params.accuracy_fn,
                sample_batch=task.sample_batch,
                min_test_length=training_params.min_range_test_length,
                max_test_length=training_params.max_range_test_length,
                total_batch_size=training_params.range_test_total_batch_size,
                sub_batch_size=training_params.range_test_sub_batch_size,
                is_autoregressive=training_params.is_autoregressive,
                device=self._device,
            )
            eval_results = evaluation.range_evaluation(
                eval_params, use_tqdm=False)

        return results, eval_results, model
