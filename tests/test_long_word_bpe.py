# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/model-template.md
"""A long word without a break (a sequence, a key, a model in a loop) is merged like a short one, and in time.

`_apply_bpe_ranks` takes another way above `_LONG_WORD_SYMBOLS`. Both ways have to give the same symbols, also for a
merge table whose order no training would produce, and the long way may not look at the whole word once per round.
"""
from __future__ import annotations

import random
import unittest
from unittest import mock

from maya_app.tok import bpe


def _short_way(symbols, ranks):
    """`_apply_bpe_ranks` with the long way switched off."""
    with mock.patch.object(bpe, "_LONG_WORD_SYMBOLS", 1 << 60):
        return bpe._apply_bpe_ranks(list(symbols), ranks)


def _merge_table(rng, letters, size, *, shuffled):
    """Merges that build on each other, in the order they were made or in any order."""
    known, merges = list(letters), []
    while len(merges) < size:
        pair = (rng.choice(known), rng.choice(known))
        if pair not in merges and len(pair[0]) + len(pair[1]) <= 12:
            merges.append(pair)
            known.append(pair[0] + pair[1])
    if shuffled:
        rng.shuffle(merges)
    return bpe._parse_merges(merges)


class _CountingRanks(dict):
    asked = 0

    def get(self, *args):
        self.asked += 1
        return super().get(*args)


class LongWordTests(unittest.TestCase):
    def test_same_symbols_as_the_short_way(self):
        rng = random.Random(2026)
        for case in range(240):
            letters = "abcdefgh"[: rng.randint(1, 8)]
            ranks = _merge_table(rng, letters, rng.randint(1, 60), shuffled=case % 2 == 1)
            length = bpe._LONG_WORD_SYMBOLS + rng.choice((0, 1, 2, rng.randint(3, 900)))
            word = [rng.choice(letters) for _ in range(length)]
            if case % 5 == 0:
                word = (word[: rng.randint(1, 6)] * length)[:length]
            with self.subTest(case=case, length=length):
                self.assertEqual(bpe._apply_bpe_ranks(list(word), ranks), _short_way(word, ranks))

    def test_overlapping_pairs_go_from_left_to_right(self):
        ranks = bpe._parse_merges([("a", "a"), ("aa", "aa"), ("aa", "a")])
        for length in range(bpe._LONG_WORD_SYMBOLS - 1, bpe._LONG_WORD_SYMBOLS + 9):
            word = ["a"] * length
            with self.subTest(length=length):
                merged = bpe._apply_bpe_ranks(list(word), ranks)
                self.assertEqual(merged, _short_way(word, ranks))
                self.assertEqual("".join(merged), "a" * length)

    def test_the_caller_keeps_its_symbols(self):
        ranks = bpe._parse_merges([("a", "b")])
        word = ["a", "b"] * bpe._LONG_WORD_SYMBOLS
        before = list(word)
        bpe._apply_bpe_ranks(word, ranks)
        self.assertEqual(word, before)

    def test_work_grows_with_the_word_and_not_with_its_square(self):
        rng = random.Random(7)
        letters = "abcdefghijklmnopqrstuvwxyz"
        ranks = _CountingRanks(_merge_table(rng, letters, 3000, shuffled=False))
        word = [rng.choice(letters) for _ in range(20_000)]
        merged = bpe._apply_bpe_ranks(word, ranks)
        self.assertEqual("".join(merged), "".join(word))
        self.assertLess(ranks.asked, 6 * len(word))

    def test_through_the_tokenizer(self):
        letters = "abcdefghijklmnopqrstuvwxyz"
        merges = [("a", "b"), ("ab", "c"), ("x", "y"), ("abc", "xy")]
        vocab = {t: i for i, t in enumerate([*letters, *("".join(m) for m in merges)])}
        tok = bpe.ByteLevelBPETokenizer(vocab, merges)
        ids = tok.encode("abcxyz" * 500)
        self.assertEqual(ids, [vocab["abcxy"], vocab["z"]] * 500)


if __name__ == "__main__":
    unittest.main()
