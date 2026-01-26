import torch

from tasks import task
from tasks.class2 import duplicate_string


class ReverseString(duplicate_string.DuplicateString):
    """A task with the goal of reversing a given string.

    The input is a string s_1 ... s_n composed of symbols from a finite set S. The
    output is the string, reversed, ie s_n ... s_1.

    Examples:
    011010 -> 010110
    """

    def sample_batch(self, rng: torch.Generator, batch_size: int,
        length: int) -> task.Batch:
        """Returns a batch of strings and their reversed version."""
        batch = super().sample_batch(rng, batch_size, length)
        batch['output'] = torch.flip(batch['input'], dims=[1])
        return batch

    def output_length(self, input_length: int) -> int:
        """Returns the output length for a given input length."""
        return input_length
