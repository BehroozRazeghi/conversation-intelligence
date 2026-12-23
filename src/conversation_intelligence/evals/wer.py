# SPDX-License-Identifier: Apache-2.0
"""Word error rate and its speaker-attributed variant.

    WER   = (substitutions + deletions + insertions) / reference words
    cpWER = WER after concatenating each speaker's words and choosing the speaker mapping that minimises
            the total number of errors ("concatenated minimum-permutation WER", Watanabe et al., CHiME-6).
            A word attributed to the wrong speaker counts as a deletion for one speaker and an insertion
            for another, so cpWER measures "who said what", not only "what was said".

Both operate on word lists; apply ``text.normalize`` to reference and hypothesis first.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .assignment import assign


def _ids(ref: Sequence[str], hyp: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    vocab: dict[str, int] = {}
    return (np.fromiter((vocab.setdefault(w, len(vocab)) for w in ref), np.int32, len(ref)),
            np.fromiter((vocab.setdefault(w, len(vocab)) for w in hyp), np.int32, len(hyp)))


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Levenshtein distance over words; one vectorised row per reference word."""
    r, h = _ids(ref, hyp)
    if not len(r) or not len(h):
        return len(r) + len(h)
    offsets = np.arange(len(h) + 1)
    prev = offsets.copy()
    for i in range(len(r)):
        row = np.empty_like(prev)
        row[0] = i + 1
        np.minimum(prev[1:] + 1, prev[:-1] + (h != r[i]), out=row[1:])
        prev = np.minimum.accumulate(row - offsets) + offsets          # insertions: carry the running minimum rightwards
    return int(prev[-1])


def align(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, int, int]]:
    """Alignment as (operation, reference index, hypothesis index); operation is one of
    ``ok``, ``sub``, ``del`` (reference word missing), ``ins`` (extra hypothesis word); the absent index is -1."""
    r, h = _ids(ref, hyp)
    n, m = len(r), len(h)
    if n * m > 400_000_000:
        raise ValueError('Sequences too long to align in memory; score shorter units')
    offsets = np.arange(m + 1)
    table = np.empty((n + 1, m + 1), np.int32)
    table[0] = offsets
    for i in range(n):
        row = table[i + 1]
        row[0] = i + 1
        np.minimum(table[i, 1:] + 1, table[i, :-1] + (h != r[i]), out=row[1:])
        row[:] = np.minimum.accumulate(row - offsets) + offsets
    ops, i, j = [], n, m
    while i or j:
        if i and j and table[i, j] == table[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            ops.append(('ok' if r[i - 1] == h[j - 1] else 'sub', i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and table[i, j] == table[i - 1, j] + 1:
            ops.append(('del', i - 1, -1))
            i -= 1
        else:
            ops.append(('ins', -1, j - 1))
            j -= 1
    return ops[::-1]


def wer(ref: Sequence[str], hyp: Sequence[str], detail: bool = True) -> dict:
    """Counts and rate for one pair of word lists. ``detail=False`` skips the alignment (faster, less memory)."""
    out = {'ref_words': len(ref), 'hyp_words': len(hyp)}
    if detail and len(ref) * len(hyp) <= 400_000_000:
        ops = align(ref, hyp)
        out.update(substitutions=sum(o[0] == 'sub' for o in ops), deletions=sum(o[0] == 'del' for o in ops),
                   insertions=sum(o[0] == 'ins' for o in ops))
        out['errors'] = out['substitutions'] + out['deletions'] + out['insertions']
    else:
        out['errors'] = edit_distance(ref, hyp)
    out['wer'] = out['errors'] / len(ref) if ref else (0.0 if not hyp else float('inf'))
    return out


def pooled(results: Sequence[dict]) -> dict:
    """Corpus-level WER: errors summed over items divided by reference words summed over items."""
    keys = ('ref_words', 'hyp_words', 'errors', 'substitutions', 'deletions', 'insertions')
    out = {k: sum(r[k] for r in results) for k in keys if all(k in r for r in results)}
    out['wer'] = out['errors'] / out['ref_words'] if out.get('ref_words') else 0.0
    return out


def cpwer(ref: dict[str, Sequence[str]], hyp: dict[str, Sequence[str]]) -> dict:
    """Speaker-attributed WER. ``ref`` and ``hyp`` map speaker label to that speaker's words in time order.
    Returns the rate, the counts, and the chosen mapping from hypothesis to reference speakers."""
    ref_names, hyp_names = list(ref), list(hyp)
    n = max(len(ref_names), len(hyp_names))
    cost = [[0.0] * n for _ in range(n)]                  # pad with empty speakers so every stream is scored
    for i in range(n):
        for j in range(n):
            r = ref[ref_names[i]] if i < len(ref_names) else []
            h = hyp[hyp_names[j]] if j < len(hyp_names) else []
            cost[i][j] = float(edit_distance(r, h))
    pairs = assign(cost) if n else []
    errors = int(sum(cost[i][j] for i, j in pairs))
    ref_words = sum(len(w) for w in ref.values())
    mapping = {hyp_names[j]: (ref_names[i] if i < len(ref_names) else None) for i, j in pairs if j < len(hyp_names)}
    return {'cpwer': errors / ref_words if ref_words else 0.0, 'errors': errors, 'ref_words': ref_words,
            'hyp_words': sum(len(w) for w in hyp.values()), 'ref_speakers': len(ref_names), 'hyp_speakers': len(hyp_names),
            'mapping': mapping}
