import torch
from torch.nn import functional as F

from tasks import task


class DuplicateString(task.GeneralizationTask):
    """A task with the goal of duplicating a string.

    The input is a string s_1 ... s_n composed of symbols from a finite set S. The
    output is the same string outputted twice without any separator, ie:
    s_1 ... s_n s_1 ... s_n

    Examples:
    101 -> 101 101
    111111 -> 111111 111111
    """

    def __init__(self, vocab_size: int = 2) -> None:
        self._vocab_size = vocab_size

    def sample_batch(self, rng: torch.Generator, batch_size: int,
        length: int) -> task.Batch:
        """Returns a batch of strings and their copies."""
        generator = rng if isinstance(rng, torch.Generator) else None
        strings = torch.randint(
            low=0,
            high=self._vocab_size,
            size=(batch_size, length),
            generator=generator,
        )
        one_hot_strings = F.one_hot(strings, num_classes=self._vocab_size).float()
        output = torch.cat([one_hot_strings, one_hot_strings], dim=1)
        return {"input": one_hot_strings, "output": output}

    @property
    def input_size(self) -> int:
        """Returns the input size for the models."""
        return self._vocab_size

    @property
    def output_size(self) -> int:
        """Returns the output size for the models."""
        return self._vocab_size

    def output_length(self, input_length: int) -> int:
        """Returns the output length for a given input length."""
        return 2 * input_length
