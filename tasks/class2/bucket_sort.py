import torch
from torch.nn import functional as F

from tasks import task


class BucketSort(task.GeneralizationTask):
    """A task with the goal of sorting tokens from a fixed alphabet.

    The input string is composed of tokens from a fixed-size alphabet, i.e.,
    `{0, 1, ..., vocab_size - 1}`, and the goal is to return the sorted string (in
    lexicographically increasing order).

    Examples:
    10204112  ->  00111224  (with `vocab_size = 5`)
    """

    def __init__(self, vocab_size: int = 5) -> None:
        self._vocab_size = vocab_size

    def sample_batch(
        self,
        rng: torch.Generator,
        batch_size: int,
        length: int,
    ) -> task.Batch:
        """Returns a batch of strings and tokens sorted by (inc.) occurrence."""
        generator = rng if isinstance(rng, torch.Generator) else None
        strings = torch.randint(
            low=0,
            high=self._vocab_size,
            size=(batch_size, length),
            generator=generator,
        )
        sorted_strings, _ = torch.sort(strings, dim=-1)

        return {
            'input': F.one_hot(strings, num_classes=self.input_size).float(),
            'output': F.one_hot(sorted_strings, num_classes=self.output_size).float(),
        }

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
        return input_length
