import functools

from experiments import curriculum as curriculum_lib
from models import ndstack_rnn
from models import rnn_core
from models import wrapper
from models import transformer

from tasks.class2 import binary_addition
from tasks.class2 import binary_multiplication
from tasks.class2 import bucket_sort
from tasks.class2 import compute_sqrt
from tasks.class1 import copy_string
from tasks.class1 import dyck
from tasks.class2 import duplicate_string
from tasks.class2 import duplicate_reverse
from tasks.class2 import missing_duplicate_string
from tasks.class2 import odds_first
from tasks.class1 import modular_arithmetic_brackets
from tasks.class1 import reverse_string
from tasks.class0 import  parity_check


MODEL_BUILDERS = {
    'rnn':
    functools.partial(wrapper.make_rnn, rnn_core=rnn_core.VanillaRNNCore),
    'lstm':
    functools.partial(wrapper.make_rnn, rnn_core=rnn_core.VanillaLSTMCore),
    'ndstack_rnn':
    functools.partial(
    wrapper.make_rnn,
    rnn_core=ndstack_rnn.NDStackVanillaRNNCore,
    inner_core=rnn_core.VanillaRNNCore),
    'structured_memory_rnn':
    wrapper.make_structured_memory_rnn,
    'ntm':
    wrapper.make_ntm,
    'transformer_encoder':
    transformer.make_transformer_encoder,
    'transformer':
    transformer.make_transformer,
}



CURRICULUM_BUILDERS = {
    'fixed': curriculum_lib.FixedCurriculum,
    'regular_increase': curriculum_lib.RegularIncreaseCurriculum,
    'reverse_exponential': curriculum_lib.ReverseExponentialCurriculum,
    'uniform': curriculum_lib.UniformCurriculum,
}

TASK_BUILDERS = {
    'parity_check':
    parity_check.ParityCheck,
    'dyck':
    dyck.Dyck,
    'modular_arithmetic_brackets':
    functools.partial(
    modular_arithmetic_brackets.ModularArithmeticBrackets, mult=True),
    'reverse_string':
    reverse_string.ReverseString,
    'missing_duplicate_string':
    missing_duplicate_string.MissingDuplicateString,
    'duplicate_string':
    duplicate_string.DuplicateString,
    'duplicate_reverse':
    duplicate_reverse.DuplicateReverse,
    'copy_string':
    copy_string.CopyString,
    'binary_addition':
    binary_addition.BinaryAddition,
    'binary_multiplication':
    binary_multiplication.BinaryMultiplication,
    'compute_sqrt':
    compute_sqrt.ComputeSqrt,
    'odds_first':
    odds_first.OddsFirst,
    'bucket_sort':
    bucket_sort.BucketSort,
}

TASK_LEVELS = {
    'parity_check': 'class0',
    'dyck': 'class1',
    'modular_arithmetic_brackets': 'class1',
    'reverse_string': 'class1',
    'stack_manipulation': 'class1',
    'solve_equation': 'class1',
    'missing_duplicate_string': 'class2',
    'compute_sqrt': 'class2',
    'duplicate_string': 'class2',
    'duplicate_reverse': 'class2',
    'copy_string': 'class2',
    'binary_addition': 'class2',
    'binary_multiplication': 'class2',
    'odds_first': 'class2',
    'bucket_sort': 'class2',
}
