# SPDX-License-Identifier: Apache-2.0
"""ROUGE-1, ROUGE-2 and ROUGE-L (F1) between a candidate summary and a reference.

Tokens are lower-cased runs of letters and digits, no stemming, the same as ``rouge-score`` with
``use_stemmer=False``; ROUGE-L uses the longest common subsequence of the whole texts. ROUGE measures word
overlap with one human summary: useful for comparing systems on the same data, weak as an absolute measure
of quality, and blind to factual errors that reuse the right words.
"""
from __future__ import annotations

import re
from collections import Counter


def tokens(text: str) -> list[str]:
    return re.findall(r'[a-z0-9]+', text.lower())


def _f1(overlap: int, candidate: int, reference: int) -> float:
    if not overlap:
        return 0.0
    p, r = overlap / candidate, overlap / reference
    return 2 * p * r / (p + r)


def _lcs(a: list[str], b: list[str]) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


def rouge(candidate: str, reference: str) -> dict[str, float]:
    c, r = tokens(candidate), tokens(reference)
    out = {}
    for n in (1, 2):
        cn, rn = Counter(zip(*[c[i:] for i in range(n)])), Counter(zip(*[r[i:] for i in range(n)]))
        out[f'rouge{n}'] = _f1(sum((cn & rn).values()), sum(cn.values()), sum(rn.values()))
    out['rougeL'] = _f1(_lcs(c, r), len(c), len(r))
    return out


def mean(rows: list[dict[str, float]]) -> dict[str, float]:
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]} if rows else {}
