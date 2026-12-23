import pytest

from conversation_intelligence.evals import judge
from conversation_intelligence.evals.rouge import rouge
from conversation_intelligence.evals.stats import bootstrap_ci, paired_bootstrap


def test_rouge_known_values():
    r = rouge('the cat sat on the mat', 'the cat lay on the mat')
    assert r['rouge1'] == pytest.approx(5 / 6) and r['rouge2'] == pytest.approx(3 / 5) and r['rougeL'] == pytest.approx(5 / 6)
    assert rouge('', 'anything') == {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
    assert rouge('Same, text!', 'same text')['rougeL'] == 1.0


def test_bootstrap_intervals():
    values = [0.1, 0.2, 0.3, 0.4, 0.5]
    lo, hi = bootstrap_ci(values, lambda xs: sum(xs) / len(xs))
    assert lo < 0.3 < hi and bootstrap_ci([0.2], lambda xs: xs[0]) == (0.2, 0.2)
    diff = paired_bootstrap([0.5, 0.6, 0.7, 0.8], [0.4, 0.5, 0.6, 0.7], lambda xs: sum(xs) / len(xs))
    assert diff['difference'] == pytest.approx(0.1) and diff['ci95'][0] == pytest.approx(0.1)


def test_item_matching_gives_precision_and_recall(fake_llm):
    llm = fake_llm({'matches': [{'predicted': 0, 'reference': 1}, {'predicted': 1, 'reference': 1}, {'predicted': 2, 'reference': None},
                                {'predicted': 9, 'reference': 0}]})
    r = judge.match_items(llm, ['fix bug', 'repair the bug', 'book room'], ['send numbers', 'fix the address bug'])
    assert r['precision'] == pytest.approx(2 / 3) and r['recall'] == pytest.approx(1 / 2)
    assert 'PREDICTED:\n0. fix bug' in llm.calls[0][1]
    assert judge.match_items(llm, [], ['x'])['recall'] == 0.0 and len(llm.calls) == 1


def test_calibration_checks_that_the_judge_orders_known_cases(fake_llm):
    meetings = [{'id': f'm{i}', 'transcript': f'transcript {i}', 'summary': [f'topic {i} was discussed.', f'decision {i} was made.', f'task {i} assigned.']}
                for i in range(4)]
    cases = judge.calibration_cases(meetings, seed=1)
    assert all(c['variants']['truncated'] == f'topic {i} was discussed.' for i, c in enumerate(cases))
    assert all(c['variants']['swapped'] != c['variants']['reference'] != c['variants']['corrupted'] for c in cases)

    def sensible(system, user):
        transcript, summary = user.split('\n\nSUMMARY:\n')
        i = transcript.split()[-1]
        own = sum(f' {i} ' in f' {s} ' for s in summary.split('.'))
        foreign = sum(1 for s in summary.split('.') if s.strip() and f' {i} ' not in f' {s} ')
        return {'unsupported_claims': [], 'missing_points': [], 'faithfulness': max(1, 5 - 2 * foreign), 'coverage': max(1, min(5, 2 * own - 1))}
    good = judge.calibrate(fake_llm(sensible), cases)
    assert all(c['correct'] == 1.0 for c in good['checks'].values()) and good['mean_scores']['reference'] == {'faithfulness': 5.0, 'coverage': 5.0}
    lenient = judge.calibrate(fake_llm({'unsupported_claims': [], 'missing_points': [], 'faithfulness': 5, 'coverage': 5}), cases)
    assert all(c['correct'] == 0.0 and c['ties'] == 1.0 for c in lenient['checks'].values())      # a judge that likes everything fails
