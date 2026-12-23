import random

import pytest

from conversation_intelligence.evals.assignment import assign
from conversation_intelligence.evals.der import der, overlap_stats
from conversation_intelligence.evals.wer import align, cpwer, edit_distance, wer
from conversation_intelligence.models import Segment
from conversation_intelligence.text import contains_quote, normalize


def reference_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def test_edit_distance_matches_textbook_implementation():
    rng = random.Random(1)
    for _ in range(200):
        a = [rng.choice('abcde') for _ in range(rng.randrange(0, 12))]
        b = [rng.choice('abcde') for _ in range(rng.randrange(0, 12))]
        assert edit_distance(a, b) == reference_distance(a, b)
        ops = align(a, b)
        assert sum(o[0] != 'ok' for o in ops) == reference_distance(a, b)
        assert [a[i] for _, i, _ in ops if i >= 0] == a and [b[j] for _, _, j in ops if j >= 0] == b


def test_wer_counts():
    r = wer('the cat sat on the mat'.split(), 'the cat sat on mat today'.split())
    assert (r['substitutions'], r['deletions'], r['insertions']) in ((0, 1, 1), (2, 0, 0))
    assert r['errors'] == 2 and r['wer'] == pytest.approx(2 / 6)
    assert wer([], [])['wer'] == 0.0


def test_normalize_makes_formatting_differences_free():
    assert normalize('Okay, it costs $12.50 -- 50% of twenty-five.') == normalize('OK it costs twelve point five zero dollars, fifty percent of twenty five')
    assert normalize('Um, we are gonna ship [laughter] on the 3rd') == 'we are going to ship on the third'.split()
    assert normalize('The colour recogniser was organised; uh-huh, mm-hmm.') == 'the color recognizer was organized'.split()
    assert contains_quote("We'll go with: web-only!", 'So we\'ll go with web only on Thursday.')
    assert not contains_quote('ship mobile first', 'So we will go with web only on Thursday.')


def test_cpwer_is_invariant_to_speaker_names_and_counts_wrong_speaker():
    ref = {'A': 'hello there how are you'.split(), 'B': 'fine thanks and you'.split()}
    assert cpwer(ref, {'x': ref['B'], 'y': ref['A']})['cpwer'] == 0.0
    moved = cpwer(ref, {'x': ref['A'][:3], 'y': ref['A'][3:] + ref['B']})        # two words given to the wrong speaker
    assert moved['errors'] == 4 and moved['cpwer'] == pytest.approx(4 / 9)       # each costs a deletion and an insertion
    extra = cpwer(ref, {'x': ref['A'], 'y': ref['B'], 'z': ['noise']})
    assert extra['errors'] == 1 and extra['mapping']['z'] is None


def test_assignment_is_optimal_on_small_matrices():
    import itertools
    rng = random.Random(2)
    for _ in range(100):
        n, m = rng.randrange(1, 5), rng.randrange(1, 5)
        cost = [[rng.random() for _ in range(m)] for _ in range(n)]
        best = min(sum(cost[i][j] for i, j in zip(rows, cols))
                   for rows in itertools.permutations(range(n), min(n, m)) for cols in itertools.permutations(range(m), min(n, m)))
        assert sum(cost[i][j] for i, j in assign(cost)) == pytest.approx(best)


def test_der_components():
    ref = [Segment(0, 10, 'A'), Segment(10, 20, 'B')]
    assert der(ref, [Segment(0, 10, 'x'), Segment(10, 20, 'y')])['der'] == 0.0
    r = der(ref, [Segment(0, 12, 'x'), Segment(12, 18, 'y')])                    # 2 s confusion, 2 s missed
    assert r['confusion'] == pytest.approx(2) and r['missed'] == pytest.approx(2) and r['der'] == pytest.approx(0.2)
    r = der(ref, [Segment(0, 10, 'x'), Segment(10, 20, 'y'), Segment(20, 25, 'x')])
    assert r['false_alarm'] == pytest.approx(5) and r['der'] == pytest.approx(0.25)
    assert der(ref, [])['der'] == 1.0


def test_der_overlap_collar_and_floor():
    ref = [Segment(0, 10, 'A'), Segment(8, 20, 'B')]                              # 2 s of overlap, 22 s of speaker time
    hyp = [Segment(0, 9, 'x'), Segment(9, 20, 'y')]                               # one speaker at a time
    r = der(ref, hyp)
    assert r['total'] == pytest.approx(22) and r['missed'] == pytest.approx(2) and r['der'] == pytest.approx(2 / 22)
    assert der(ref, hyp, skip_overlap=True)['der'] == 0.0
    shifted = [Segment(0.2, 9, 'x'), Segment(9, 19.8, 'y')]
    assert der(ref, shifted)['der'] > der(ref, shifted, collar=0.25)['der']
    stats = overlap_stats(ref)
    assert stats['overlap'] == pytest.approx(2) and stats['single_speaker_der_floor'] == pytest.approx(2 / 22)
