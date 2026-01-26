import dataclasses
import random
from typing import Any, Callable, Mapping

import numpy as np
import torch
import tqdm


_Batch = Mapping[str, torch.Tensor]


@dataclasses.dataclass
class EvaluationParams:
    """The parameters used for range evaluation of networks."""
    model: torch.nn.Module

    accuracy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    sample_batch: Callable[[Any, int, int], _Batch]

    max_test_length: int
    total_batch_size: int
    sub_batch_size: int  # We use this to avoid memory overflow.
    min_test_length: int = 1

    is_autoregressive: bool = False
    
    device: torch.device = torch.device('cpu')


def range_evaluation(
    eval_params: EvaluationParams,
    use_tqdm: bool = False,
) -> list[Mapping[str, Any]]:

    model = eval_params.model.to(eval_params.device)
    was_training = model.training
    model.eval()

    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)

    results = []
    lengths = range(eval_params.min_test_length, eval_params.max_test_length + 1)
    if use_tqdm:
        lengths = tqdm.tqdm(lengths)
    with torch.no_grad():
        for length in lengths:
            sub_accuracies = []
            for _ in range(eval_params.total_batch_size // eval_params.sub_batch_size):
                batch = eval_params.sample_batch(
                    None, eval_params.sub_batch_size, length)

                inputs = batch['input'].to(eval_params.device)
                targets = batch['output'].to(eval_params.device)

                if eval_params.is_autoregressive:
                    outputs = model(inputs, targets, sample=True, hard_operation=True)
                else:
                    outputs = model(inputs, hard_operation=True)


                sub_accuracies.append(
                    float(torch.mean(eval_params.accuracy_fn(outputs, targets)).cpu()))
            log_data = {
                'length': length,
                'accuracy': np.mean(sub_accuracies),
            }
            results.append(log_data)

    if was_training:
        model.train()
    return results
