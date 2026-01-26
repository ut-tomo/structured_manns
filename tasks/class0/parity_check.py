import torch
from torch.nn import functional as F

from tasks import task


class ParityCheck(task.GeneralizationTask):
    """A task with the goal of counting the number of '1' in a string, modulo 2.

    The input is a string, composed of 0s and 1s. If the result is even, the class
    is 0, otherwise it's 1.

    Examples:
    1010100 -> 3 1s (odd) -> class 1
    01111 -> 4 1s (even) -> class 0
    """

    def sample_batch(
        self,
        rng: torch.Generator,
        batch_size: int,
        length: int
    ) -> task.Batch:
        
        """Returns a batch of strings and the expected class."""
        generator = rng if isinstance(rng, torch.Generator) else None
        strings = torch.randint(
            low=0, high=2, size=(batch_size, length), generator=generator)
        n_b = torch.sum(strings, dim=1) % 2
        n_b = F.one_hot(n_b, num_classes=2).float()
        one_hot_strings = F.one_hot(strings, num_classes=2).float()
        return {"input": one_hot_strings, "output": n_b}

    @property
    def input_size(self) -> int:
        """Returns the input size for the models."""
        return 2

    @property
    def output_size(self) -> int:
        """Returns the output size for the models."""
        return 2
