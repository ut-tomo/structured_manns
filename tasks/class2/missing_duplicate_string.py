import torch
from torch.nn import functional as F

from tasks import task


class MissingDuplicateString(task.GeneralizationTask):
    """A task with the goal of finding the missing symbol in a duplicated string.

    Given a binary string that is presented twice with exactly one element omitted
    (denoted by the placeholder token `2`), predict the value of that element.
    Thus, an agent trying to solve this task needs to recognize the underlying
    duplicated string to be able to produce the correct output.
    If the length is odd, the duplicated strings of length `length // 2` are
    padded with the empty token `3`.

    Examples
    01100210  ->  1   (the substring is 0110, so the missing value is 1)
    1011213   ->  0   (the subtring is 101, so the missing value is 0)
    """

    def sample_batch(
        self,
        rng: torch.Generator,
        batch_size: int,
        length: int,
    ) -> task.Batch:
        """Returns a batch of strings and the expected class."""
        # For `length == 1`, we cannot meaningfully define substrings of length
        # `length // 2`, so we arbitrarily set the inputs and outputs to `1`.
        if length == 1:
            inputs = torch.ones((batch_size, length), dtype=torch.long)
            outputs = torch.ones((batch_size,), dtype=torch.long)
            return {
                'input':
                F.one_hot(inputs, num_classes=self.input_size).float(),
                'output':
                F.one_hot(outputs, num_classes=self.output_size).float(),
            }

        generator = rng if isinstance(rng, torch.Generator) else None
        strings = torch.randint(
            low=0,
            high=2,
            size=(batch_size, length // 2),
            generator=generator,
        )
        duplicated_strings = torch.cat((strings, strings), dim=-1)
        indices = torch.randint(
            low=0,
            high=duplicated_strings.shape[1],
            size=(batch_size,),
            generator=generator,
        )
        output = duplicated_strings[torch.arange(batch_size), indices]
        masked_strings = duplicated_strings.clone()
        masked_strings[torch.arange(batch_size), indices] = 2

        # If `length` is odd, we pad the strings with the empty token `3` at the end
        # to ensure that the final input length is equal to `length` given the two
        # substrings of length `length // 2`.
        padding = torch.full((batch_size, length % 2), fill_value=3, dtype=torch.long)
        padded_strings = torch.cat((masked_strings, padding), dim=-1)

        return {
            'input': F.one_hot(padded_strings, num_classes=self.input_size).float(),
            'output': F.one_hot(output, num_classes=self.output_size).float()
        }

    @property
    def input_size(self) -> int:
        """Returns the input size for the models."""
        return 4

    @property
    def output_size(self) -> int:
        """Returns the output size for the models."""
        return 2
