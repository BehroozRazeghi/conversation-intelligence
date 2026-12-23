# SPDX-License-Identifier: Apache-2.0
"""Render the charts in docs/figures from the committed result files.

    python scripts/make_figures.py            # writes docs/figures/*.png and *.svg

Every number drawn is read from a file in results/; nothing is simulated. A chart is skipped when its
result file is missing.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'figures'
BLUE, ORANGE, AQUA, GRAY, VIOLET = '#257de0', '#f47230', '#00b894', '#9a9a9a', '#7c5cd6'
INK, INK2, GRID = '#191919', '#5c5c5c', '#e6e6e6'
# Fixed meanings across charts: recording condition, and the three parts of diarization error.
CONDITION = {'serial': ('#b5b5b5', 'Turn-taking only (no overlap)'), 'overlap': (BLUE, 'Original timing (with overlap)')}
PART = {'missed': (ORANGE, 'Missed speech'), 'false_alarm': (VIOLET, 'False alarm'), 'confusion': (AQUA, 'Speaker confusion')}
ASR_NAME = {'local:parakeet-tdt-0.6b-v2': 'Parakeet TDT 0.6B v2', 'local:whisper-base.en': 'Whisper base.en',
            'local:whisper-tiny.en': 'Whisper tiny.en', 'local:moonshine-base': 'Moonshine base'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.edgecolor': GRID, 'axes.linewidth': 1,
    'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK, 'axes.titlesize': 11.5,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'axes.titlelocation': 'left', 'axes.titlepad': 10,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'svg.fonttype': 'none',
})


def load(name):
    path = ROOT / 'results' / name
    return json.loads(path.read_text()) if path.exists() else None


def clean(ax, grid_axis='x'):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def left_title(fig, text, y=1.0, size=13.5):
    """Figure title aligned with the leftmost drawn element (tick labels included), not the axes frame."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
    left = min(box.x0 for box in boxes if box is not None)
    x = fig.transFigure.inverted().transform((left, 0))[0]
    fig.suptitle(text, x=x, y=y, ha='left', fontsize=size, fontweight='bold', color=INK)
    return x


def note(fig, x, text, y=-0.02):
    fig.text(x, y, text, ha='left', va='top', fontsize=9, color=INK2, linespacing=1.45)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=170, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)
    print('wrote', OUT / f'{name}.png')


def pct(x, digits=1):
    return f'{100 * x:.{digits}f}%'


def overlap():
    data = load('ami_annotations.json')
    if not data:
        return
    test = data['overlap']['test']
    meetings = sorted(test['per_meeting'].items(), key=lambda kv: kv[1]['overlap_share_of_speech'])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 5.0), gridspec_kw={'width_ratios': [1.1, 1], 'wspace': 0.28})
    values = [v['overlap_share_of_speech'] for _, v in meetings]
    a.barh(range(len(meetings)), values, height=0.62, color=BLUE)
    a.set_yticks(range(len(meetings)), [k for k, _ in meetings], fontsize=9.5)
    for i, v in enumerate(values):
        a.text(v + 0.004, i, pct(v, 0), va='center', fontsize=9, color=INK2)
    pooled = test['overlap_share_of_speech']
    a.set_xlim(0, max(values) * 1.16)
    a.set_ylim(-0.6, len(meetings) - 0.4)
    a.xaxis.set_major_formatter(lambda x, _: pct(x, 0))
    a.text(0.985, 0.06, f'All 16 meetings pooled: {pct(pooled)}', transform=a.transAxes, ha='right', fontsize=10.5, color=INK, fontweight='bold')
    a.set_title('A  Share of speech time with two or more speakers')
    clean(a)
    labels = ['Strict: no collar,\noverlap scored', 'Collar 0.25 s,\noverlap scored', 'Collar 0.25 s,\noverlap excluded']
    keys = ['strict', 'collar_0.25', 'collar_0.25_no_overlap']
    floors = [test['floor'][k]['der'] for k in keys]
    b.bar(range(3), floors, width=0.5, color=ORANGE)
    for i, k in enumerate(keys):
        lo, hi = test['floor'][k]['ci95']
        if floors[i] > 1e-6:
            b.plot([i, i], [lo, hi], color=INK, linewidth=1.2)
        b.text(i + 0.06, floors[i] + 0.003, pct(floors[i]), ha='left', va='bottom', fontsize=10.5, color=INK, fontweight='bold')
        labels[i] += f"\n\nscores {pct(test['floor'][k]['scored_share_of_speaker_time'], 0)} of\nspeaker time"
    b.set_xticks(range(3), labels, fontsize=9.3)
    b.set_xlim(-0.5, 2.5)
    b.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    b.set_ylim(0, 0.2)
    b.yaxis.set_major_formatter(lambda x, _: pct(x, 0))
    b.set_title('B  DER floor of a one-speaker-at-a-time diarizer')
    clean(b, 'y')
    x = left_title(fig, 'Overlapping speech in the AMI test meetings, and the diarization error it guarantees', y=1.02)
    note(fig, x, 'Computed from the reference speaker segments of the 16 AMI test meetings (7.3 hours of speech); no audio or model involved. '
                 'Panel B: every boundary and identity is correct, only the second\nvoice in overlapped speech is missing. Lines: 95% bootstrap interval over meetings. '
                 'Source: results/ami_annotations.json.', y=-0.1)
    save(fig, 'overlap')


def summary_baselines():
    data = load('ami_annotations.json')
    if not data:
        return
    block, cues = data['summaries']['all'], data['cues']['all']
    names = {'lead': 'First 150 words', 'random': 'Random utterances', 'extractive': 'Extractive summarizer\n(this package)',
             'oracle_linked': 'Utterances the annotators\nlinked to their summary'}
    order = ['lead', 'random', 'extractive', 'oracle_linked']
    fig, axes = plt.subplots(1, 5, figsize=(13.4, 3.7), gridspec_kw={'width_ratios': [1, 1, 1, 0.42, 1.25], 'wspace': 0.12})
    axes[3].set_visible(False)
    for ax, (metric, title) in zip(axes[:3], (('rouge1', 'ROUGE-1'), ('rouge2', 'ROUGE-2'), ('rougeL', 'ROUGE-L'))):
        for i, key in enumerate(order):
            value, (lo, hi) = block['systems'][key][metric], block['systems'][key][f'{metric}_ci95']
            ax.barh(i, value, height=0.55, color=VIOLET if key == 'oracle_linked' else GRAY if key != 'extractive' else BLUE)
            ax.plot([lo, hi], [i, i], color=INK, linewidth=1.2)
            ax.text(hi + 0.012, i, f'{value:.3f}', va='center', fontsize=9.5, color=INK)
        ax.set_yticks(range(4), [names[k] for k in order] if ax is axes[0] else [''] * 4, fontsize=9.8)
        ax.set_xlim(0, 0.34)
        ax.set_ylim(3.6, -0.6)
        ax.set_title(title)
        clean(ax)
    ax = axes[4]
    rows = [('decision', 'Decisions'), ('action', 'Action items')]
    for i, (key, label) in enumerate(rows):
        c = cues[key]
        for j, (field, colour, name) in enumerate((('precision', INK2, 'precision'), ('recall', '#b5b5b5', 'recall'))):
            y = i + (j - 0.5) * 0.36
            ax.barh(y, c[field], height=0.3, color=colour)
            ax.text(c[field] + 0.008, y, f'{name} {c[field]:.2f}', va='center', fontsize=9.5, color=INK)
        ax.plot([c['base_rate']] * 2, [i - 0.42, i + 0.42], color=INK, linewidth=1.2, linestyle=(0, (3, 2)))
    ax.text(cues['decision']['base_rate'] + 0.006, -0.56, 'share of utterances\nthat are linked (dashed)', fontsize=8.6, color=INK2, va='center')
    ax.set_yticks(range(2), [label for _, label in rows], fontsize=9.8)
    ax.set_xlim(0, 0.52)
    ax.set_ylim(1.6, -0.85)
    ax.set_title('Cue-phrase detectors')
    clean(ax)
    x = left_title(fig, 'What works without a language model on AMI: extractive summaries and cue phrases', y=1.08)
    note(fig, x, f"ROUGE F1 against the human abstractive summary, {block['meetings']} AMI meetings, {block['budget_words']}-word summaries; lines: 95% bootstrap interval over meetings. "
                 f"Cue phrases: utterance-level precision and recall against the utterances\nannotators linked to the decisions and actions sections "
                 f"({cues['decision']['meetings']} and {cues['action']['meetings']} meetings). Manual transcripts, no audio. Source: results/ami_annotations.json.", y=-0.06)
    save(fig, 'summary_baselines')


def asr_models():
    data = load('audio_benchmark.json')
    if not data:
        return
    variants = data['variants']
    specs = sorted(variants['overlap']['asr'], key=lambda s: variants['overlap']['asr'][s]['wer'])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 3.6), gridspec_kw={'width_ratios': [1.5, 1], 'wspace': 0.08})
    for i, spec in enumerate(specs):
        for variant, dy in (('serial', -0.17), ('overlap', 0.17)):
            e = variants[variant]['asr'][spec]
            colour = CONDITION[variant][0]
            a.barh(i + dy, e['wer'], height=0.3, color=colour)
            a.plot(e['ci95'], [i + dy] * 2, color=INK, linewidth=1.2)
            a.text(e['ci95'][1] + 0.006, i + dy, pct(e['wer']), va='center', fontsize=9.5, color=INK)
    a.set_yticks(range(len(specs)), [ASR_NAME.get(s, s) for s in specs])
    a.set_ylim(len(specs) - 0.45, -0.75)
    a.set_xlim(0, max(variants['overlap']['asr'][s]['ci95'][1] for s in specs) * 1.18)
    a.xaxis.set_major_formatter(lambda x, _: pct(x, 0))
    a.set_title('A  Word error rate (lower is better)')
    handles = [plt.Rectangle((0, 0), 1, 1, color=CONDITION[v][0]) for v in ('serial', 'overlap')]
    a.legend(handles, [CONDITION[v][1] for v in ('serial', 'overlap')], loc='upper right', frameon=False, fontsize=9.5, handlelength=1.2)
    clean(a)
    speed = [variants['serial']['asr'][s]['speed_x_realtime'] for s in specs]
    b.barh(range(len(specs)), speed, height=0.5, color=GRAY)
    for i, v in enumerate(speed):
        b.text(v + max(speed) * 0.02, i, f'{v:.1f}x', va='center', fontsize=9.5, color=INK)
    b.set_yticks(range(len(specs)), [''] * len(specs))
    b.set_ylim(len(specs) - 0.45, -0.75)
    b.set_xlim(0, max(speed) * 1.18)
    b.set_title(f'B  Speed on {data["threads"]} CPU threads (times real time)')
    clean(b)
    n = len(variants['overlap']['recordings'])
    minutes = f"{variants['serial']['audio_minutes']:.0f} and {variants['overlap']['audio_minutes']:.0f}"
    x = left_title(fig, 'Model choice: accuracy and speed of four local recognizers, with and without overlapping speech', y=1.09)
    note(fig, x, f'Controlled benchmark: words, speakers and turn timing of {n} AMI test-meeting excerpts, re-voiced with synthetic speech ({minutes} minutes of audio). Synthetic, clean, close-talking audio:\n'
                 'compare the models and the two conditions with each other, not with published AMI numbers. Lines: 95% bootstrap interval over recordings. Speed is measured on the recordings without overlap.\n'
                 'Source: results/audio_benchmark.json.', y=-0.08)
    save(fig, 'asr_models')


def diarization():
    data = load('audio_benchmark.json')
    if not data:
        return
    variants = data['variants']
    rows = [('overlap', 'local_titanet-small_t0.5', 'TitaNet-S, threshold 0.5 (default)'),
            ('overlap', 'local_titanet-small_t0.6', 'TitaNet-S, threshold 0.6 (best on development set)'),
            ('overlap', 'local_titanet-small_t0.6_oracle-n', 'TitaNet-S, number of speakers given'),
            ('overlap', 'local_wespeaker-resnet34_t0.6', 'WeSpeaker ResNet34, threshold 0.6'),
            ('serial', 'local_titanet-small_t0.5', 'TitaNet-S, threshold 0.5, audio without overlap')]
    rows = [r for r in rows if r[1] in variants[r[0]]['diarization']]
    fig, ax = plt.subplots(figsize=(10.4, 0.62 * len(rows) + 1.5))
    for i, (variant, key, label) in enumerate(rows):
        e, left = variants[variant]['diarization'][key]['strict'], 0.0
        for part, (colour, _) in PART.items():
            ax.barh(i, e[part], left=left, height=0.5, color=colour, edgecolor='white', linewidth=1.5)
            left += e[part]
        ax.text(left + 0.004, i, f"{pct(e['der'])}   (collar 0.25 s: {pct(variants[variant]['diarization'][key]['collar_0.25']['der'])})", va='center', fontsize=9.8, color=INK)
    floor = variants['overlap']['reference']['single_speaker_der_floor']
    last_overlap = max(i for i, r in enumerate(rows) if r[0] == 'overlap')
    ax.plot([floor, floor], [-0.42, last_overlap + 0.42], color=INK, linewidth=1.1, linestyle=(0, (4, 3)))
    ax.text(floor, -0.52, f'one-speaker-at-a-time floor {pct(floor)}', fontsize=9, color=INK2, va='bottom', ha='center')
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.set_ylim(len(rows) - 0.45, -1.0)
    ax.set_xlim(0, max(variants[v]['diarization'][k]['strict']['der'] for v, k, _ in rows) * 1.55)
    ax.xaxis.set_major_formatter(lambda x, _: pct(x, 0))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in PART.values()]
    ax.legend(handles, [n for _, n in PART.values()], loc='lower right', ncol=1, frameon=False, fontsize=9.5, handlelength=1.2)
    clean(ax)
    x = left_title(fig, 'Diarization error by component (strict scoring: no collar, overlap counted)', y=1.04)
    note(fig, x, 'Local pipeline: pyannote segmentation 3.0 + speaker embeddings + clustering. Rows 1-4: audio with overlapping speech; the dashed line is the error a system without overlap output cannot avoid there.\n'
                 f'Re-voiced AMI test excerpts ({len(variants["overlap"]["recordings"])} recordings, synthetic speech). Source: results/audio_benchmark.json.', y=-0.06)
    save(fig, 'diarization')


def attribution():
    data = load('audio_benchmark.json')
    if not data:
        return
    variants = data['variants']
    system = 'local_titanet-small_t0.5'
    rows = [('words|reference', 'Word-level, reference speaker segments'), (f'words|{system}', 'Word-level, diarizer output'),
            ('turns|reference', 'Per-turn, reference speaker segments'), (f'turns|{system}', 'Per-turn, diarizer output')]
    if f'words|{system}' not in variants['overlap']['attribution']:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.5), sharey=True, gridspec_kw={'wspace': 0.08})
    top = max(v['attribution'][k]['ci95'][1] for v in variants.values() for k, _ in rows if k in v['attribution']) * 1.25
    for ax, variant in zip(axes, ('serial', 'overlap')):
        block = variants[variant]['attribution']
        for i, (key, _) in enumerate(rows):
            if key not in block:
                continue
            e = block[key]
            ax.barh(i, e['cpwer'], height=0.5, color=CONDITION[variant][0])
            ax.plot(e['ci95'], [i, i], color=INK, linewidth=1.2)
            ax.plot([e['wer']] * 2, [i - 0.33, i + 0.33], color=INK, linewidth=2)
            ax.text(e['ci95'][1] + top * 0.012, i, pct(e['cpwer']), va='center', fontsize=9.8, color=INK)
        ax.set_yticks(range(len(rows)), [label for _, label in rows])
        ax.set_ylim(len(rows) - 0.45, -0.6)
        ax.set_xlim(0, top)
        ax.xaxis.set_major_formatter(lambda x, _: pct(x, 0))
        ax.set_title(CONDITION[variant][1])
        clean(ax)
    x = left_title(fig, 'Who said what: speaker-attributed word error (cpWER) for the two attribution strategies', y=1.09)
    note(fig, x, 'Bar: cpWER, which also counts words given to the wrong speaker. Black tick: plain WER of the same output, so the gap between tick and bar end is the cost of attribution errors.\n'
                 f'Recognizer: {ASR_NAME.get(variants["overlap"]["attribution"]["words|reference"]["asr"], "")}. Lines: 95% bootstrap interval over recordings. Re-voiced AMI test excerpts (synthetic speech). '
                 'Source: results/audio_benchmark.json.', y=-0.08)
    save(fig, 'attribution')


def latency():
    stream, tts = load('streaming.json'), load('tts.json')
    if not stream:
        return
    names = {'streaming:zipformer-en-streaming': 'Streaming Zipformer', 'chunked:parakeet-tdt-0.6b-v2': 'Pauses + Parakeet',
             'chunked:moonshine-base': 'Pauses + Moonshine base'}
    designs = list(stream['designs'])
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.1), gridspec_kw={'wspace': 0.16})
    panels = (('first_word', 'A  Speech start to first word (s)'), ('final', 'B  Speech end to final text (s)'))
    for ax, (key, title) in zip(axes[:2], panels):
        for i, d in enumerate(designs):
            e = stream['designs'][d]
            colour = BLUE if d.startswith('streaming') else GRAY
            ax.barh(i, e[f'{key}_p50'], height=0.5, color=colour)
            ax.plot([e[f'{key}_p50'], e[f'{key}_p90']], [i, i], color=INK, linewidth=1.2)
            ax.plot([e[f'{key}_p90']], [i], marker='|', color=INK, markersize=8)
            ax.text(e[f'{key}_p90'] + 0.12, i, f"{e[f'{key}_p50']:.2f}", va='center', fontsize=9.8, color=INK)
        ax.set_yticks(range(len(designs)), [names.get(d, d) for d in designs] if ax is axes[0] else [''] * len(designs))
        ax.set_ylim(len(designs) - 0.45, -0.6)
        ax.set_xlim(0, max(stream['designs'][d][f'{key}_p90'] for d in designs) * 1.25)
        ax.set_title(title)
        clean(ax)
    ax = axes[2]
    for i, d in enumerate(designs):
        e = stream['designs'][d]
        ax.barh(i, e['wer'], height=0.5, color=BLUE if d.startswith('streaming') else GRAY)
        ax.plot(e['wer_ci95'], [i, i], color=INK, linewidth=1.2)
        ax.text(e['wer_ci95'][1] + 0.004, i, pct(e['wer']), va='center', fontsize=9.8, color=INK)
    ax.set_yticks(range(len(designs)), [''] * len(designs))
    ax.set_ylim(len(designs) - 0.45, -0.6)
    ax.set_xlim(0, max(stream['designs'][d]['wer_ci95'][1] for d in designs) * 1.3)
    ax.xaxis.set_major_formatter(lambda x, _: pct(x, 0))
    ax.set_title('C  WER of the final text')
    clean(ax)
    x = left_title(fig, 'Batch versus real time: latency and accuracy of three live transcription set-ups', y=1.12)
    extra = ''
    if tts:
        extra = ' Speech synthesis, time to first audio: ' + ', '.join(
            f"{k.split(':')[1]} {v['first_audio_p50'] * 1000:.0f} ms" for k, v in tts['voices'].items()) + ' (results/tts.json).'
    note(fig, x, f"{stream['utterances']} single utterances (mean {stream['mean_utterance_seconds']:.1f} s) from the re-voiced test set, replayed in {stream['chunk_ms']} ms blocks on {stream['threads']} CPU threads; "
                 f"bar and number: median, line: to the 90th percentile.\nSource: results/streaming.json.{extra}", y=-0.1)
    save(fig, 'latency')


if __name__ == '__main__':
    overlap()
    summary_baselines()
    asr_models()
    diarization()
    attribution()
    latency()
