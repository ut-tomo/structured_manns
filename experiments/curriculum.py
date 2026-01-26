import abc
from collections.abc import Collection
import random

import numpy as np


class Curriculum(abc.ABC):
    @abc.abstractmethod
    def sample_sequence_length(
        self,
        step: int
    ) -> int:
        """Samples a sequence length from the current distribution."""


class FixedCurriculum(Curriculum):
    def __init__(
        self,
        sequence_length: int
    ):
        super().__init__()
        self._sequence_length = sequence_length

    def sample_sequence_length(
        self,
        step: int
    ) -> int:
        
        del step
        return self._sequence_length


class UniformCurriculum(Curriculum):
    def __init__(
        self,
        values: Collection[int]
    ):
        super().__init__()
        self._values = tuple(values)

    def sample_sequence_length(self, step: int) -> int:
        del step
        return random.choice(self._values)


class ReverseExponentialCurriculum(Curriculum):
    def __init__(self, values: Collection[int], tau: bool):
        super().__init__()
        self._values = tuple(values)
        self._tau = tau

    def sample_sequence_length(
        self,
        step: int
    ) -> int:
        
        """Returns a length sampled from a reverse exponential distribution."""
        del step
        probs = self._tau**np.array(self._values)
        probs = np.array(probs, dtype=np.float32)
        probs = probs / np.sum(probs)
        return np.random.choice(self._values, p=probs)


class RegularIncreaseCurriculum(Curriculum):
    def __init__(
        self,
        initial_sequence_length: int,
        increase_frequency: int,
        increase_amount: int,
        sample_all_length: bool
    ):
        super().__init__()
        self._initial_sequence_length = initial_sequence_length
        self._increase_frequency = increase_frequency
        self._increase_amount = increase_amount
        self._sample_all_length = sample_all_length

    def sample_sequence_length(
        self,
        step: int
    ) -> int:
        
        if not self._sample_all_length:
            return self._initial_sequence_length + self._increase_amount * (
                step // self._increase_frequency
            )
        return (
            self._initial_sequence_length
            + self._increase_amount
            * np.random.randint(0, step // self._increase_frequency + 1)
        )
