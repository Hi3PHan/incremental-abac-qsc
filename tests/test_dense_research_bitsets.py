import random

import pytest

from src.research.evaluate import Evaluator, positions
from src.research.model import Catalogue
from src.research.protocol import sample_bits


def old_positions(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length() - 1
        bits ^= low


def test_sparse_dense_and_partial_bytes_preserve_order_and_seeded_sampling():
    rng = random.Random(101)
    masks = [0, 1, 2, (1 << 1025) - 1, (1 << 100003) | (1 << 9) | 1]
    masks += [rng.getrandbits(2051) for _ in range(10)]
    for mask in masks:
        expected = list(old_positions(mask))
        assert list(positions(mask)) == expected
        n = min(len(expected), (len(expected) + 1) // 2)
        selected = random.Random(809).sample(expected, n)
        assert sample_bits(mask, .5, 809) == sum(1 << i for i in selected)


def test_permission_packing_is_idempotent_and_has_no_padding_bits():
    c = Catalogue({f'u{i}': {} for i in range(7)}, {f'r{i}': {} for i in range(13)}, ('read', 'write', 'audit'))
    e = Evaluator(c)
    all_permissions = [e.permission(i) for i in range(e.n)]
    assert e.permission_bits(all_permissions + all_permissions) == e.all_bits
    subset = random.Random(307).sample(all_permissions, 100)
    expected = 0
    for p in subset:
        expected |= 1 << e.index(p)
    assert e.permission_bits(iter(subset + subset[:10])) == expected
    assert e.permission_bits([]) == 0
    with pytest.raises(KeyError):
        e.permission_bits([('unknown', 'r0', 'read')])


def test_first_position_is_stable_and_negative_masks_are_rejected():
    assert next(positions((1 << 100003) | (1 << 19))) == 19
    with pytest.raises(ValueError):
        next(positions(-1))
