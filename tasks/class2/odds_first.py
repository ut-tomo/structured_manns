import torch
from torch.nn import functional as F

from tasks import task


class OddsFirst(task.GeneralizationTask):
    """A task with the goal of outputting a string's tokens at odd indices first.

    The input is a string s_1 ... s_n composed of symbols from a finite set S. The
    output is the same string, but where the values at odd indexes have been put
    first: s_1 s_3 s_5 ... s_2 s_4 s_6 ...

    Examples:
    00110101 -> 0100 0111
    110 -> 10 1
    """

    def __init__(self, vocab_size: int = 2) -> None:
        self._vocab_size = vocab_size

    def sample_batch(self, rng: torch.Generator, batch_size: int,
        length: int) -> task.Batch:
        """Returns a batch of strings and their outputs."""
        generator = rng if isinstance(rng, torch.Generator) else None
        strings = torch.randint(
            low=0,
            high=self._vocab_size,
            size=(batch_size, length),
            generator=generator,
        )
        one_hot_strings = F.one_hot(strings, num_classes=self._vocab_size).float()
        output = torch.cat(
            [one_hot_strings[:, 1::2], one_hot_strings[:, ::2]], dim=1)
        return {"input": one_hot_strings, "output": output}

    @property
    def input_size(self) -> int:
        """Returns the input size for the model."""
        return self._vocab_size

    @property
    def output_size(self) -> int:
        """Returns the output size for the model."""
        return self._vocab_size

    def output_length(self, input_length: int) -> int:
        """Returns the output length for the model."""
        return input_length
