import torch

from tasks import task
from tasks.class2 import duplicate_string


class DuplicateReverse(duplicate_string.DuplicateString):
    """A task with the goal of duplicating the reversed version of a string.

    The input is a string s_1 ... s_n composed of symbols from a finite set S.
    The output is the reversed string outputted twice without any separator:
    s_n ... s_1 s_n ... s_1

    Examples:
    101 -> 101 101
    011010 -> 010110 010110
    """

    def sample_batch(self, rng: torch.Generator, batch_size: int,
        length: int) -> task.Batch:
        """Returns a batch of strings and their reversed duplicates."""
        batch = super().sample_batch(rng, batch_size, length)
        reversed_strings = torch.flip(batch['input'], dims=[1])
        batch['output'] = torch.cat([reversed_strings, reversed_strings], dim=1)
        return batch

    def output_length(self, input_length: int) -> int:
        """Returns the output length for a given input length."""
        return 2 * input_length
