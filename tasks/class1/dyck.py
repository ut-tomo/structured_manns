from __future__ import annotations

from typing import Optional

import torch
from torch.nn import functional as F

from tasks import task


class DyckOracle:
    """Dyck-k membership oracle for tokenized bracket sequences."""

    @staticmethod
    def is_dyck(seq: list[int], k: int) -> bool:
        valid, _ = DyckOracle.scan(seq, k)
        return valid

    @staticmethod
    def max_depth(seq: list[int], k: int) -> int:
        _, max_depth = DyckOracle.scan(seq, k)
        return max_depth

    @staticmethod
    def scan(seq: list[int], k: int) -> tuple[bool, int]:
        valid, max_depth, _ = DyckOracle._scan(seq, k)
        return valid, max_depth

    @staticmethod
    def scan_with_underflow(seq: list[int], k: int) -> tuple[bool, int, bool]:
        return DyckOracle._scan(seq, k)

    @staticmethod
    def _scan(seq: list[int], k: int) -> tuple[bool, int, bool]:
        stack: list[int] = []
        max_depth = 0
        underflow = False
        for token in seq:
            if token < 0 or token >= 2 * k:
                return False, max_depth, underflow
            if token < k:
                stack.append(token)
                if len(stack) > max_depth:
                    max_depth = len(stack)
                continue
            close_type = token - k
            if not stack:
                return False, max_depth, True
            if stack[-1] != close_type:
                return False, max_depth, underflow
            stack.pop()
        return len(stack) == 0, max_depth, underflow

    @staticmethod
    def find_matching_pairs(seq: list[int], k: int) -> list[tuple[int, int]]:
        """Find all matching open/close bracket pairs in a valid Dyck string.
        
        Returns:
            List of (open_pos, close_pos) tuples for each matched pair.
            Empty list if sequence is invalid.
        """
        if not DyckOracle.is_dyck(seq, k):
            return []
        
        pairs: list[tuple[int, int]] = []
        stack: list[tuple[int, int]] = []  # (position, type)
        
        for pos, token in enumerate(seq):
            if token < k:
                # Open bracket
                stack.append((pos, token))
            else:
                # Close bracket
                close_type = token - k
                if stack and stack[-1][1] == close_type:
                    open_pos, _ = stack.pop()
                    pairs.append((open_pos, pos))
        
        return pairs


class Dyck(task.GeneralizationTask):
    """Dyck-k membership task (binary classification) with online generation.

    Token ids are:
    - 0..k-1: opening brackets
    - k..2k-1: matching closing brackets
    """

    def __init__(
        self,
        k: int = 2,
        *,
        p_hard_neg: float = 0.2,
        p_easy_neg: Optional[float] = None,
        hard_neg_probs: Optional[dict[str, float]] = None,
        max_tries: int = 50,
        p_open_base: float = 0.5,
        pos_depth_mode: str = "natural",
        pos_target_depth_range: Optional[tuple[int, int]] = None,
        pos_target_depth_prob: float = 0.0,
        eval_min_length: int = 41,
        eval_bin_size: int = 20,
        eval_p_hard_neg: Optional[float] = None,
        eval_p_easy_neg: Optional[float] = None,
        eval_hard_neg_probs: Optional[dict[str, float]] = None,
        swap_steps: Optional[list[int]] = None,
        swap_steps_choices: Optional[list[int]] = None,
        swap_steps_probs: Optional[list[float]] = None,
        mismatch_count_choices: Optional[list[int]] = None,
        mismatch_count_probs: Optional[list[float]] = None,
        underflow_severity_choices: Optional[list[int]] = None,
        underflow_severity_probs: Optional[list[float]] = None,
        eval_neg_mode: str = "mixed",
    ) -> None:
        if k < 2:
            raise ValueError("k must be >= 2.")
        if p_hard_neg < 0.0 or p_hard_neg > 1.0:
            raise ValueError("p_hard_neg must be in [0, 1].")
        if p_easy_neg is not None and (p_easy_neg < 0.0 or p_easy_neg > 1.0):
            raise ValueError("p_easy_neg must be in [0, 1].")
        if max_tries < 1:
            raise ValueError("max_tries must be >= 1.")
        if p_open_base < 0.0 or p_open_base > 1.0:
            raise ValueError("p_open_base must be in [0, 1].")
        if pos_depth_mode not in {"natural", "target"}:
            raise ValueError("pos_depth_mode must be 'natural' or 'target'.")
        if pos_target_depth_prob < 0.0 or pos_target_depth_prob > 1.0:
            raise ValueError("pos_target_depth_prob must be in [0, 1].")
        if pos_target_depth_range is not None:
            if (
                len(pos_target_depth_range) != 2
                or pos_target_depth_range[0] < 1
                or pos_target_depth_range[1] < 1
                or pos_target_depth_range[0] > pos_target_depth_range[1]
            ):
                raise ValueError("pos_target_depth_range must be a (min, max) pair >= 1.")
        if eval_min_length < 1:
            raise ValueError("eval_min_length must be >= 1.")
        if eval_bin_size < 1:
            raise ValueError("eval_bin_size must be >= 1.")
        if eval_p_hard_neg is not None and (eval_p_hard_neg < 0.0 or eval_p_hard_neg > 1.0):
            raise ValueError("eval_p_hard_neg must be in [0, 1].")
        if eval_p_easy_neg is not None and (eval_p_easy_neg < 0.0 or eval_p_easy_neg > 1.0):
            raise ValueError("eval_p_easy_neg must be in [0, 1].")
        if eval_neg_mode not in {
            "mixed",
            "mismatch_only",
            "swap_only",
            "underflow_only",
            "paired_mismatch_only",
        }:
            raise ValueError(
                "eval_neg_mode must be one of mixed, mismatch_only, swap_only, underflow_only, paired_mismatch_only."
            )

        self._k = k
        self._p_hard_neg = p_hard_neg
        self._p_easy_neg = p_easy_neg
        self._hard_neg_probs = self._normalize_hard_probs(hard_neg_probs)
        self._max_tries = max_tries
        self._p_open_base = p_open_base
        self._pos_depth_mode = pos_depth_mode
        self._pos_target_depth_range = pos_target_depth_range
        self._pos_target_depth_prob = pos_target_depth_prob
        self._eval_min_length = eval_min_length
        self._eval_min_length_even = self._normalize_length(
            self._eval_min_length, is_eval=True
        )
        self._eval_bin_size = eval_bin_size
        self._eval_p_hard_neg = eval_p_hard_neg
        self._eval_p_easy_neg = eval_p_easy_neg
        self._eval_hard_neg_probs = (
            self._normalize_hard_probs(eval_hard_neg_probs)
            if eval_hard_neg_probs is not None
            else None
        )
        self._swap_steps_choices = swap_steps_choices or swap_steps or [1, 3]
        self._swap_steps_probs = self._normalize_choice_probs(
            self._swap_steps_choices, swap_steps_probs, "swap_steps_probs"
        )
        self._mismatch_count_choices = mismatch_count_choices or [1]
        self._mismatch_count_probs = self._normalize_choice_probs(
            self._mismatch_count_choices, mismatch_count_probs, "mismatch_count_probs"
        )
        self._underflow_severity_choices = underflow_severity_choices or [1]
        self._underflow_severity_probs = self._normalize_choice_probs(
            self._underflow_severity_choices,
            underflow_severity_probs,
            "underflow_severity_probs",
        )
        self._eval_neg_mode = eval_neg_mode

    def sample_batch(
        self,
        rng: torch.Generator,
        batch_size: int,
        length: int,
    ) -> task.Batch:
        """Returns a batch of strings and membership labels."""
        generator = rng if isinstance(rng, torch.Generator) else None
        raw_length = length
        if length < 1:
            inputs = torch.zeros((batch_size, 0), dtype=torch.long)
            outputs = torch.zeros((batch_size,), dtype=torch.long)
            return {
                "input": F.one_hot(inputs, num_classes=self.input_size).float(),
                "output": F.one_hot(outputs, num_classes=self.output_size).float(),
                "meta": [],
            }
        use_eval_policy = raw_length >= self._eval_min_length
        length = self._normalize_length(raw_length, is_eval=use_eval_policy)

        seeds = torch.randint(
            low=0,
            high=2**31 - 1,
            size=(batch_size,),
            generator=generator,
        )
        sequences = []
        labels = []
        meta = []
        for idx in range(batch_size):
            seed = int(seeds[idx].item())
            local_gen = torch.Generator().manual_seed(seed)
            is_pos = self._rand(local_gen) < 0.5
            if is_pos:
                seq, max_depth, target_depth = self._generate_positive(length, local_gen)
                label = 1
                neg_type = "pos"
                edit_dist = 0
            else:
                seq, neg_type, edit_dist = self._generate_negative(
                    length, local_gen, use_eval_policy=use_eval_policy
                )
                label = 0
                max_depth = DyckOracle.max_depth(seq, self._k)
                target_depth = -1

            sequences.append(seq)
            labels.append(label)
            meta.append(
                {
                    "T": length,
                    "T_raw": raw_length,
                    "k": self._k,
                    "label": label,
                    "neg_type": neg_type,
                    "edit_dist": edit_dist,
                    "max_depth": max_depth,
                    "depth_bin": self._depth_bin(max_depth),
                    "edit_bin": self._edit_bin(edit_dist),
                    "is_eval_policy": use_eval_policy,
                    "pos_target_depth": target_depth,
                    "seed": seed,
                    "bin_id": self._bin_id(length),
                }
            )

        inputs = torch.tensor(sequences, dtype=torch.long)
        outputs = torch.tensor(labels, dtype=torch.long)
        return {
            "input": F.one_hot(inputs, num_classes=self.input_size).float(),
            "output": F.one_hot(outputs, num_classes=self.output_size).float(),
            "meta": meta,
        }

    @property
    def input_size(self) -> int:
        """Returns the input size for the models."""
        return 2 * self._k

    @property
    def output_size(self) -> int:
        """Returns the output size for the models."""
        return 2

    def _normalize_hard_probs(
        self, probs: Optional[dict[str, float]]
    ) -> dict[str, float]:
        if probs is None:
            probs = {"mismatch": 0.5, "swap": 0.4, "underflow": 0.1}
        total = sum(max(0.0, float(val)) for val in probs.values())
        if total <= 0.0:
            raise ValueError("hard_neg_probs must sum to a positive value.")
        return {key: max(0.0, float(val)) / total for key, val in probs.items()}

    def _normalize_choice_probs(
        self,
        choices: list[int],
        probs: Optional[list[float]],
        name: str,
    ) -> list[float]:
        if not choices:
            raise ValueError(f"{name} choices must be non-empty.")
        for choice in choices:
            if not isinstance(choice, int) or choice < 1:
                raise ValueError(f"{name} choices must be positive integers.")
        if probs is None:
            return [1.0 / len(choices) for _ in choices]
        if len(probs) != len(choices):
            raise ValueError(f"{name} must match the number of choices.")
        total = sum(max(0.0, float(val)) for val in probs)
        if total <= 0.0:
            raise ValueError(f"{name} must sum to a positive value.")
        return [max(0.0, float(val)) / total for val in probs]

    def _bin_id(self, length: int) -> int:
        if length < self._eval_min_length_even:
            return -1
        return (length - self._eval_min_length_even) // self._eval_bin_size

    def _depth_bin(self, max_depth: int) -> int:
        if max_depth < 10:
            return 0
        if max_depth < 20:
            return 1
        if max_depth < 40:
            return 2
        if max_depth < 80:
            return 3
        return 4

    def _edit_bin(self, edit_dist: int) -> int:
        if edit_dist <= 0:
            return -1
        if edit_dist == 1:
            return 0
        if edit_dist <= 3:
            return 1
        if edit_dist <= 7:
            return 2
        return 3

    def _rand(self, generator: torch.Generator) -> float:
        return float(torch.rand((), generator=generator).item())

    def _randint(self, low: int, high: int, generator: torch.Generator) -> int:
        return int(torch.randint(low=low, high=high, size=(1,), generator=generator).item())

    def _sample_choice(
        self,
        choices: list[int],
        probs: list[float],
        generator: torch.Generator,
    ) -> int:
        pick = self._rand(generator)
        cumulative = 0.0
        for choice, prob in zip(choices, probs):
            cumulative += prob
            if pick <= cumulative:
                return choice
        return choices[-1]

    def _resolve_easy_prob(self, *, use_eval_policy: bool) -> float:
        if use_eval_policy:
            if self._eval_p_easy_neg is not None:
                return self._eval_p_easy_neg
            if self._eval_p_hard_neg is not None:
                return 1.0 - self._eval_p_hard_neg
        if self._p_easy_neg is not None:
            return self._p_easy_neg
        return 1.0 - self._p_hard_neg

    def _resolve_hard_probs(self, *, use_eval_policy: bool) -> dict[str, float]:
        hard_probs = self._hard_neg_probs
        if use_eval_policy and self._eval_hard_neg_probs is not None:
            hard_probs = self._eval_hard_neg_probs
        if use_eval_policy and self._eval_neg_mode != "mixed":
            mode_map = {
                "mismatch_only": "mismatch",
                "swap_only": "swap",
                "underflow_only": "underflow",
                "paired_mismatch_only": "paired_mismatch",
            }
            hard_probs = {mode_map[self._eval_neg_mode]: 1.0}
        return hard_probs

    def _normalize_length(self, length: int, *, is_eval: bool) -> int:
        if length == 1:
            return 2
        if length % 2 != 0:
            return length + 1 if is_eval else length - 1
        return length

    def _select_target_depth(self, length: int, generator: torch.Generator) -> int:
        if self._pos_depth_mode != "target":
            return -1
        if self._pos_target_depth_range is None:
            return -1
        if self._pos_target_depth_prob <= 0.0:
            return -1
        if self._rand(generator) >= self._pos_target_depth_prob:
            return -1
        min_depth, max_depth = self._pos_target_depth_range
        feasible_max = max(1, length // 2)
        max_depth = min(max_depth, feasible_max)
        min_depth = min(min_depth, max_depth)
        if max_depth < 1:
            return -1
        return self._randint(min_depth, max_depth + 1, generator)

    def _random_sequence(self, length: int, generator: torch.Generator) -> list[int]:
        tokens = torch.randint(
            low=0,
            high=self.input_size,
            size=(length,),
            generator=generator,
        )
        return tokens.tolist()

    def _generate_positive(
        self,
        length: int,
        generator: torch.Generator,
    ) -> tuple[list[int], int, int]:
        target_depth = self._select_target_depth(length, generator)
        stack: list[int] = []
        seq: list[int] = []
        max_depth = 0
        for t in range(length):
            remaining_after = length - t - 1
            depth = len(stack)
            can_open = remaining_after >= depth + 1
            can_close = depth > 0
            if not can_close and not can_open:
                raise RuntimeError("Invalid Dyck generation state.")
            if target_depth > 0:
                if not can_open:
                    open_choice = False
                elif not can_close:
                    open_choice = True
                elif depth < target_depth:
                    open_choice = self._rand(generator) < 0.9
                else:
                    open_choice = self._rand(generator) < 0.1
            else:
                if not can_open:
                    open_choice = False
                elif not can_close:
                    open_choice = True
                else:
                    depth_ratio = depth / max(1, remaining_after)
                    open_prob = self._p_open_base * (1.0 - depth_ratio)
                    open_prob = max(0.0, min(1.0, open_prob))
                    open_choice = self._rand(generator) < open_prob

            if open_choice:
                bracket_type = self._randint(0, self._k, generator)
                stack.append(bracket_type)
                if len(stack) > max_depth:
                    max_depth = len(stack)
                seq.append(bracket_type)
            else:
                bracket_type = stack.pop()
                seq.append(bracket_type + self._k)
        return seq, max_depth, target_depth

    def _generate_negative(
        self,
        length: int,
        generator: torch.Generator,
        *,
        use_eval_policy: bool,
    ) -> tuple[list[int], str, int]:
        p_easy = self._resolve_easy_prob(use_eval_policy=use_eval_policy)
        hard_probs = self._resolve_hard_probs(use_eval_policy=use_eval_policy)

        if self._rand(generator) < p_easy:
            return self._generate_easy_negative(length, generator)

        hard = self._generate_hard_negative(length, generator, hard_probs)
        if hard is not None:
            return hard

        return self._generate_easy_negative(length, generator)

    def _generate_easy_negative(
        self,
        length: int,
        generator: torch.Generator,
    ) -> tuple[list[int], str, int]:
        for _ in range(self._max_tries):
            seq = self._random_sequence(length, generator)
            if not DyckOracle.is_dyck(seq, self._k):
                return seq, "easy", 0
        return self._random_sequence(length, generator), "easy", 0

    def _generate_hard_negative(
        self,
        length: int,
        generator: torch.Generator,
        hard_probs: dict[str, float],
    ) -> Optional[tuple[list[int], str, int]]:
        types = list(hard_probs.keys())
        probs = [hard_probs[t] for t in types]
        for _ in range(self._max_tries):
            pos_seq, _, _ = self._generate_positive(length, generator)
            neg_type = self._sample_type(types, probs, generator)
            if neg_type == "mismatch":
                count = self._sample_choice(
                    self._mismatch_count_choices, self._mismatch_count_probs, generator
                )
                candidate = self._apply_mismatch_multi(pos_seq, generator, count)
                edit_dist = count
            elif neg_type == "paired_mismatch":
                count = self._sample_choice(
                    self._mismatch_count_choices, self._mismatch_count_probs, generator
                )
                candidate = self._apply_paired_mismatch(pos_seq, generator, count)
                edit_dist = 2 * count  # Both open and close are changed
            elif neg_type == "swap":
                steps = self._sample_choice(
                    self._swap_steps_choices, self._swap_steps_probs, generator
                )
                candidate = self._apply_swap(pos_seq, generator, steps)
                edit_dist = 2 * steps
            elif neg_type == "underflow":
                severity = self._sample_choice(
                    self._underflow_severity_choices,
                    self._underflow_severity_probs,
                    generator,
                )
                candidate = self._apply_underflow(pos_seq, generator, severity)
                edit_dist = 2 * severity
            else:
                candidate = None
                edit_dist = 0

            if candidate is None:
                continue
            if neg_type == "underflow":
                valid, _, underflow = DyckOracle.scan_with_underflow(candidate, self._k)
                if underflow and not valid:
                    return candidate, neg_type, edit_dist
                continue
            if not DyckOracle.is_dyck(candidate, self._k):
                return candidate, neg_type, edit_dist
        return None

    def _sample_type(
        self,
        types: list[str],
        probs: list[float],
        generator: torch.Generator,
    ) -> str:
        pick = self._rand(generator)
        cumulative = 0.0
        for t, p in zip(types, probs):
            cumulative += p
            if pick <= cumulative:
                return t
        return types[-1]

    def _apply_mismatch_multi(
        self,
        seq: list[int],
        generator: torch.Generator,
        count: int,
    ) -> Optional[list[int]]:
        """Apply simple type mismatch to close brackets.
        
        Note: This method is kept for backward compatibility but is not recommended
        for evaluation as it can be defeated by parity checking.
        Use paired_mismatch (crossing structure) instead.
        """
        if self._k < 2:
            return None
        if count < 1:
            return None
        close_positions = [i for i, tok in enumerate(seq) if tok >= self._k]
        if len(close_positions) < count:
            return None
        
        candidate = list(seq)
        perm = torch.randperm(len(close_positions), generator=generator).tolist()
        for idx in [close_positions[i] for i in perm[:count]]:
            token = candidate[idx]
            current_type = token - self._k
            new_type = self._randint(0, self._k, generator)
            while new_type == current_type:
                new_type = self._randint(0, self._k, generator)
            candidate[idx] = new_type + self._k
        
        return candidate

    def _apply_swap(
        self,
        seq: list[int],
        generator: torch.Generator,
        steps: int,
    ) -> Optional[list[int]]:
        if len(seq) < 2:
            return None
        candidate = list(seq)
        for _ in range(steps):
            i = self._randint(0, len(candidate), generator)
            j = self._randint(0, len(candidate), generator)
            while j == i:
                j = self._randint(0, len(candidate), generator)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        return candidate

    def _apply_underflow(
        self,
        seq: list[int],
        generator: torch.Generator,
        severity: int,
    ) -> Optional[list[int]]:
        if len(seq) < 3:
            return None
        if severity < 1:
            return None
        close_positions = [i for i in range(1, len(seq)) if seq[i] >= self._k]
        if not close_positions:
            return None
        for _ in range(self._max_tries):
            idx = close_positions[self._randint(0, len(close_positions), generator)]
            if idx <= 1:
                continue
            max_pos = idx - 1
            if max_pos <= 1:
                new_pos = 1
            else:
                if severity == 1:
                    new_pos = self._randint(1, idx, generator)
                else:
                    biased = self._rand(generator) ** float(severity)
                    new_pos = 1 + int(biased * (max_pos - 1))
            candidate = list(seq)
            token = candidate.pop(idx)
            candidate.insert(new_pos, token)
            if candidate[0] >= self._k:
                continue
            return candidate
        return None

    def _apply_paired_mismatch(
        self,
        seq: list[int],
        generator: torch.Generator,
        count: int,
    ) -> Optional[list[int]]:
        """Create crossing dependencies (pseudo-knot structure) by swapping close brackets.
        
        Strategy: Swap close brackets to break nested structure while preserving parity.
        Example: ( [ ] ) -> ( [ ) ]  (swap positions of ] and ))
        
        Properties:
        - Preserves parity: each type appears an even number of times
        - Creates invalid structure: crossing dependencies violate Dyck language
        - Defeats counter-based models: requires stack tracking to detect
        
        Args:
            seq: Valid Dyck sequence
            generator: Random generator
            count: Number of swaps to perform (typically 1-2)
        
        Returns:
            Invalid Dyck sequence with crossing structure, or None if generation failed
        """
        if self._k < 2:
            return None
        if count < 1:
            return None
        
        # Find all matching pairs using oracle
        pairs = DyckOracle.find_matching_pairs(seq, self._k)
        if len(pairs) < 2:  # Need at least 2 pairs to create crossing
            return None
        
        # Try multiple times to generate an invalid sequence with crossing structure
        for attempt in range(self._max_tries):
            candidate = list(seq)
            
            # Perform 'count' swaps to create crossing dependencies
            swaps_performed = 0
            attempted_swaps = set()
            
            for _ in range(count):
                # Find pairs that can create crossing
                nested_pairs = []
                for i, (open1, close1) in enumerate(pairs):
                    for j, (open2, close2) in enumerate(pairs):
                        if i != j and open1 < open2 < close2 < close1:
                            # pair j is nested inside pair i
                            swap_key = tuple(sorted([i, j]))
                            if swap_key not in attempted_swaps:
                                nested_pairs.append((i, j))
                
                if nested_pairs:
                    # Prefer nested pairs for guaranteed crossing
                    selected = nested_pairs[self._randint(0, len(nested_pairs), generator)]
                    outer_idx, inner_idx = selected
                    _, close_outer = pairs[outer_idx]
                    _, close_inner = pairs[inner_idx]
                    candidate[close_outer], candidate[close_inner] = candidate[close_inner], candidate[close_outer]
                    attempted_swaps.add(tuple(sorted([outer_idx, inner_idx])))
                    swaps_performed += 1
                elif len(pairs) >= 2:
                    # Fallback: swap any two close brackets
                    perm = torch.randperm(len(pairs), generator=generator).tolist()
                    pair1_idx, pair2_idx = perm[0], perm[1]
                    _, close1 = pairs[pair1_idx]
                    _, close2 = pairs[pair2_idx]
                    candidate[close1], candidate[close2] = candidate[close2], candidate[close1]
                    attempted_swaps.add(tuple(sorted([pair1_idx, pair2_idx])))
                    swaps_performed += 1
            
            # CRITICAL: Always verify with oracle that result is invalid
            if not DyckOracle.is_dyck(candidate, self._k):
                return candidate
        
        # Failed to generate invalid string after max_tries
        return None


def _run_sanity_checks() -> None:
    generator = torch.Generator().manual_seed(0)
    task_instance = Dyck(k=2)
    lengths = [1, 2, 3, 4, 5, 6, 8, 10]
    for length in lengths:
        batch = task_instance.sample_batch(generator, batch_size=64, length=length)
        tokens = batch["input"].argmax(-1).tolist()
        labels = batch["output"].argmax(-1).tolist()
        for seq, label, meta in zip(tokens, labels, batch["meta"]):
            assert len(seq) % 2 == 0
            assert meta["T_raw"] == length
            assert meta["T"] == len(seq)
            assert meta["is_eval_policy"] is False
            valid, _, underflow = DyckOracle.scan_with_underflow(seq, task_instance._k)
            if label == 1:
                assert valid
                assert meta["neg_type"] == "pos"
                assert meta["pos_target_depth"] == -1
            else:
                assert not valid
                if meta["neg_type"] == "underflow":
                    assert underflow

    eval_batch = task_instance.sample_batch(generator, batch_size=4, length=41)
    for meta in eval_batch["meta"]:
        assert meta["T_raw"] == 41
        assert meta["T"] == 42
        assert meta["bin_id"] == 0
        assert meta["is_eval_policy"] is True

    train_batch = task_instance.sample_batch(generator, batch_size=4, length=3)
    for meta in train_batch["meta"]:
        assert meta["T_raw"] == 3
        assert meta["T"] == 2

    train_batch = task_instance.sample_batch(generator, batch_size=4, length=40)
    for meta in train_batch["meta"]:
        assert meta["T_raw"] == 40
        assert meta["T"] == 40
        assert meta["bin_id"] == -1

    pos_seq, _, _ = task_instance._generate_positive(10, generator)
    mismatch = task_instance._apply_mismatch_multi(pos_seq, generator, 1)
    assert mismatch is not None
    diffs = [i for i, (a, b) in enumerate(zip(pos_seq, mismatch)) if a != b]
    assert len(diffs) == 1
    idx = diffs[0]
    assert pos_seq[idx] >= task_instance._k
    assert mismatch[idx] >= task_instance._k
    assert (mismatch[idx] - task_instance._k) != (pos_seq[idx] - task_instance._k)

    underflow_neg = None
    for _ in range(20):
        candidate = task_instance._generate_hard_negative(
            10, generator, {"underflow": 1.0}
        )
        if candidate is None:
            continue
        seq, neg_type, _ = candidate
        valid, _, underflow = DyckOracle.scan_with_underflow(seq, task_instance._k)
        if neg_type == "underflow" and underflow and not valid:
            underflow_neg = seq
            break
    assert underflow_neg is not None

    eval_task = Dyck(
        k=2,
        p_easy_neg=0.0,
        eval_neg_mode="mismatch_only",
    )
    eval_batch = eval_task.sample_batch(generator, batch_size=64, length=41)
    for meta in eval_batch["meta"]:
        if meta["label"] == 0 and meta["is_eval_policy"]:
            assert meta["neg_type"] == "mismatch"

    target_task = Dyck(
        k=2,
        pos_depth_mode="target",
        pos_target_depth_range=(6, 8),
        pos_target_depth_prob=1.0,
    )
    natural_depths = []
    target_depths = []
    natural_gen = torch.Generator().manual_seed(1)
    target_gen = torch.Generator().manual_seed(2)
    for _ in range(50):
        _, max_depth, _ = task_instance._generate_positive(20, natural_gen)
        natural_depths.append(max_depth)
        _, max_depth, target_depth = target_task._generate_positive(20, target_gen)
        target_depths.append(max_depth)
        assert target_depth >= 1
    assert sum(target_depths) / len(target_depths) > sum(natural_depths) / len(natural_depths)

    multi_mismatch = task_instance._apply_mismatch_multi(pos_seq, generator, 2)
    assert multi_mismatch is not None
    diffs = [i for i, (a, b) in enumerate(zip(pos_seq, multi_mismatch)) if a != b]
    assert len(diffs) >= 2


if __name__ == "__main__":
    _run_sanity_checks()
