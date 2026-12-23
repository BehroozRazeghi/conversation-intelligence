# Evaluation

![What is measured](figures/evaluation.png)

This page reports every measurement behind the README, how it was made, and what it does not show.
All numbers are in `results/`; each section names its file and the script that wrote it.

Three kinds of evidence are kept apart:

1. **Real AMI annotations.** Computed from the human transcripts, speaker segments and summaries of the AMI
   Meeting Corpus. No audio, no model, no randomness beyond a fixed seed.
2. **AMI re-voiced.** A controlled audio benchmark built from AMI annotations with synthetic speech.
3. **Runs that need your machine.** Real AMI audio, hosted services and language models. Scripts only.

The environment where the benchmarks ran had 2 CPU threads, no GPU, and network access limited to PyPI and
GitHub, which is why the third group is not filled in.

## Metrics

| Metric | Measures | Definition |
|---|---|---|
| WER | what was said | (substitutions + deletions + insertions) / reference words, after text normalisation |
| cpWER | who said what | WER on each speaker's concatenated words, under the speaker mapping that minimises total errors |
| DER | who spoke when | (missed speech + false alarm + speaker confusion) / reference speaker time |
| ROUGE-1/2/L | summary overlap | F1 of unigram, bigram and longest-common-subsequence overlap with a human summary |
| Time to first word | live responsiveness | from the start of speech to the first text shown |
| Final latency | live completeness | from the end of speech to the final text |
| Time to first audio | voice responsiveness | from the request to the first synthesized audio block |

Text normalisation (`text.py`) is applied to reference and hypothesis alike: lower case, punctuation removed,
digits spelled out, hesitations removed, contractions such as "gonna" expanded, and British spellings folded
to American ones (AMI transcripts are British; most recognizers write American).

DER has scoring conventions that change the number for the same output. *Strict* scores everything.
A *collar* removes 0.25 s on each side of every reference boundary. *Overlap excluded* also removes every
region where two reference speakers are active. This page reports strict DER first and the others beside it.

### The metric code agrees with the reference tools

`benchmarks/metric_check.py` scores corrupted copies of the 16 AMI test references (dropped, replaced and
inserted words; shifted, dropped and relabelled segments; a block of words moved to another speaker) with this
package and with the reference implementations. Largest absolute difference over the 16 meetings
(`results/metric_check.json`):

| Metric | Reference tool | Largest difference |
|---|---|---|
| WER | jiwer 4.0.0 | 0e+00 |
| cpWER | meeteval 0.4.3 | 0e+00 |
| DER (strict, collar, overlap excluded) | pyannote.metrics 4.3.0 | 7e-16 |
| ROUGE-1/2/L | rouge-score 0.1.2 | 0e+00 |

## 1. Real AMI annotations

Script: `benchmarks/ami_annotations.py`. File: `results/ami_annotations.json`. Speaker segments and data
splits are those of the pyannote AMI diarization setup (word-level segments, "only words").

### Overlapping speech

![Overlap](figures/overlap.png)

| Split | Meetings | Speech | Overlapped share of speech | Range over meetings |
|---|---|---|---|---|
| train | 136 | 66.0 h | 13.4% | 2.7% to 30.5% |
| dev | 18 | 7.6 h | 14.1% | 4.0% to 25.5% |
| test | 16 | 7.3 h | 14.6% | 4.3% to 30.0% |

A system that outputs one speaker at a time must miss the second voice in every overlapped region. Taking the
reference itself, keeping at each instant only the speaker who has held the floor longest, and scoring it
gives the error such a system cannot avoid (test split, 95% bootstrap interval over meetings):

| Scoring | DER floor | Interval | Share of speaker time that is scored |
|---|---|---|---|
| Strict | 14.6% | 10.4% to 18.5% | 100% |
| Collar 0.25 s | 9.5% | 5.4% to 13.7% | 77% |
| Collar 0.25 s, overlap excluded | 0.0% | | 63% |

Two things follow. A DER figure means little without its scoring convention: the same perfect-but-single-speaker
output scores between 14.6% and zero. And the lenient conventions achieve their lower numbers by
not scoring a quarter to a third of the speech, which is exactly the part that is hard.

### Summaries without a language model

Human abstractive summaries exist for 142 AMI meetings (mean length 162 words). Each
system produces at most 150 words from the manual transcript.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| First 150 words of the meeting | 0.214 | 0.028 | 0.122 |
| Random utterances | 0.237 | 0.029 | 0.130 |
| Extractive summarizer in this package | 0.252 | 0.031 | 0.132 |
| Utterances the annotators linked to their summary (oracle) | 0.241 | 0.035 | 0.135 |

![Summary baselines](figures/summary_baselines.png)

The extractive summarizer beats the first-150-words and random baselines on ROUGE-1 by a few points. The more
informative row is the last one: even the utterances that the annotators themselves linked to their summary
reach only ROUGE-1 0.241 and ROUGE-2 0.035. A written summary of a meeting shares few word
sequences with what was said, so selecting utterances has a low ceiling on this metric, and ROUGE cannot
separate a good extractive summary from a mediocre one here. This is the reason summary quality needs a judge
that reads the transcript (below), and the reason the extractive summarizer is a fallback, not the product.

On the 12 test meetings with a summary, the full rule-based extractor scores ROUGE-1 0.272, ROUGE-2
0.032, ROUGE-L 0.140 (`results/extraction_rules.json`).

### Cue phrases for decisions and action items

AMI annotators linked utterances to the "decisions" and "actions" sections of their summaries. Scoring the
rule-based detectors at utterance level against those links:

| Detector | Meetings | Linked utterances (base rate) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Decisions | 129 | 3.7% | 0.111 | 0.059 | 0.077 |
| Action items | 101 | 1.2% | 0.040 | 0.347 | 0.072 |

Cue phrases are about three times better than chance and still wrong nine times out of ten. In design
meetings, decisions are rarely announced with "we decided"; they emerge over several turns. The scripted
example in `examples/` flatters the rules because it was written the way people imagine meetings go. This is
a negative result and the motivation for the language-model extractor.

## 2. AMI re-voiced: a controlled audio benchmark

Scripts: `benchmarks/revoice.py`, `audio_bench.py`, `streaming_bench.py`, `tts_bench.py`.
Files: `results/audio_benchmark.json`, `diarization_dev.json`, `streaming.json`, `tts.json`.

### How the audio is made, and what that implies

For each of the 16 AMI test meetings, the turns that start in minutes 5 to 10 are taken from the manual
transcript. Each turn is synthesized with Piper (`libritts_r` voice), one fixed voice per participant, and
loudness differs between participants. The clips are mixed in two ways:

- **Original timing ("overlap").** Each turn starts where it started in the meeting, so speakers talk over
  each other as they did: 9.9% of speech time is overlapped. 81 minutes of audio.
- **Turn-taking only ("serial").** The same clips one after another with pauses of 0.25 to 1 s and no overlap.
  62 minutes of audio.

Both contain the same 12,638 reference words. References are exact because the audio is generated from
them.

What this benchmark is: a way to compare models and strategies on meeting-style language and turn-taking, and
to isolate the effect of overlap, with a few CPU-hours and no corpus download. What it is not: AMI. The speech
is synthetic, read, clean and close-talking; the voices are a random draw from an audiobook corpus; real
overlap in AMI is higher (14.6% over whole meetings). Synthesized hesitations ("uh", "mm-hmm") are removed
from the reference by normalisation but are sometimes recognized as words such as "a", which adds roughly one
point of insertions to every system. Rankings and differences between conditions are the result; absolute
values will not match real recordings.

### Recognition

![Recognizers](figures/asr_models.png)

| Model | WER, no overlap | WER, with overlap | Speed (2 threads) | Download |
|---|---|---|---|---|
| Parakeet TDT 0.6B v2 | 7.6% (6.5% to 8.9%) | 19.0% (14.8% to 23.4%) | 8.8x | 630 MB |
| Whisper base.en | 11.0% (9.6% to 12.9%) | 22.7% (18.7% to 26.7%) | 6.2x | 200 MB |
| Moonshine base | 13.7% (12.1% to 15.4%) | 23.9% (19.9% to 27.7%) | 14.7x | 280 MB |
| Whisper tiny.en | 14.1% (11.5% to 17.3%) | 26.0% (22.2% to 29.5%) | 13.0x | 110 MB |

Intervals are 95% bootstrap intervals over the 16 recordings. Speed is audio duration divided by processing
time on the no-overlap recordings, including voice activity detection.

- Parakeet is the most accurate in both conditions and faster than Whisper base.en.
- Overlap roughly doubles the error of every model. For Parakeet the increase is almost entirely deletions
  (261 to 1606): when two people speak at once the recognizer writes down one of them.
  Substitutions rise only from 400 to 532.
- The intervals under overlap are wide because the amount of overlap differs a lot between recordings.

### Diarization

![Diarization](figures/diarization.png)

| System (audio with overlap unless noted) | DER strict | Missed | False alarm | Confusion | DER, collar 0.25 s | Speaker count correct |
|---|---|---|---|---|---|---|
| TitaNet-S, threshold 0.5 (default) | 15.0% | 6.3% | 0.5% | 8.2% | 8.8% | 9 of 16 |
| TitaNet-S, threshold 0.6 (best on development recordings) | 19.1% | 6.2% | 0.5% | 12.4% | 13.2% | 6 of 16 |
| TitaNet-S, number of speakers given | 14.9% | 6.2% | 0.6% | 8.0% | 8.3% | 16 of 16 |
| WeSpeaker ResNet34, threshold 0.6 | 16.0% | 6.2% | 0.6% | 9.1% | 9.6% | 6 of 16 |
| TitaNet-S, threshold 0.5, audio without overlap | 15.4% | 6.2% | 0.3% | 9.0% | 9.6% | 7 of 16 |

The one-speaker-at-a-time floor on this audio is 9.8%. Missed speech (6.3%) is below
the floor because the segmentation model does output overlapping speakers.

**Threshold selection, reported as it happened.** The clustering threshold was tuned on four separately
re-voiced AMI development meetings (strict DER, audio with overlap):

| Embedding model | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|
| TitaNet-S | 18.9% | 16.1% | 13.9% | 17.2% |  |
| WeSpeaker ResNet34 |  | 18.5% | 14.0% | 15.5% | 16.9% |

Both models were best at 0.6 on the development recordings, so 0.6 was the pre-selected setting. On the test
recordings it was worse than the untuned default of 0.5 (19.1% against 15.0%). Four recordings were
too few to choose a threshold, and the lesson is recorded here rather than hidden: the package default stays
at 0.5, which is the upstream default and was not chosen on the test set. The 0.5 row is therefore not a tuned
result, and the comparison between embedding models at 0.6 should be read as inconclusive.

- Speaker confusion is the largest component. The speaker count was right in only
  9 of 16 recordings at the default threshold, but counting is not the main cause: with the true
  count given, confusion is still 8.0%. Most of it is short turns credited to the wrong one of the
  right speakers.
- Giving the true number of speakers does not lower the pooled DER relative to the default (14.9% against 15.0%),
  but it repairs the 0.6 setting (19.1% to 14.9%). A known count makes the result insensitive to the threshold.
- Removing overlap from the audio did not make diarization easier (15.4%). On this data the diarizer
  is limited by telling similar voices apart in short turns, not by overlap.
- Diarization runs at about 14x real time on 2 threads.

### Speaker attribution

![Attribution](figures/attribution.png)

cpWER with Parakeet as the recognizer:

| Strategy and speaker segments | cpWER, no overlap | cpWER, with overlap |
|---|---|---|
| Word-level, reference speaker segments | 7.6% (6.6% to 9.0%) | 20.1% (15.5% to 24.7%) |
| Per-turn, reference speaker segments | 7.4% (6.4% to 8.8%) | 18.4% (14.8% to 22.2%) |
| Word-level, diarizer output (default) | 22.7% (16.7% to 29.2%) | 28.2% (21.6% to 35.5%) |
| Per-turn, diarizer output (default) | 22.9% (16.9% to 29.6%) | 29.0% (22.7% to 36.0%) |

- With perfect speaker segments, attribution costs almost nothing: cpWER equals WER without overlap
  (7.6%) and is about one point above it with overlap.
- With the real diarizer, cpWER triples without overlap (7.6% to 22.7%). The words are the same;
  they are credited to the wrong person. For "who said what", diarization quality matters more than the
  choice of recognizer.
- The two strategies are not significantly different. Per-turn minus word-level cpWER, paired bootstrap over
  recordings, with overlap: -1.6 points (95% interval -3.4 to +0.2) with reference segments and
  +0.8 points (95% interval 0.0 to +1.9) with the diarizer. Word-level is the default because it needs one
  recognition pass and was never worse with real diarizer output.
- With the 0.6 threshold the same comparison favours word-level attribution
  (+2.3 points (95% interval +0.9 to +3.8)): the worse the segments, the more it costs to cut audio at them.

### Batch versus real time

![Latency](figures/latency.png)

146 single utterances (mean 5.1 s) cut from the no-overlap recordings, each padded with 0.5 s of silence before
and 2 s after, replayed in 100 ms blocks through `streaming.simulate`. Median, with the 90th percentile in
brackets:

| Design | Speech start to first word | Speech end to final text | WER of final text | Compute speed |
|---|---|---|---|---|
| Streaming Zipformer | 0.73 s (1.03 s) | 1.49 s (1.67 s) | 17.8% | 8x |
| Pauses + Parakeet | 5.21 s (10.22 s) | 0.92 s (1.28 s) | 6.8% | 15x |
| Pauses + Moonshine base | 5.03 s (9.81 s) | 0.77 s (1.01 s) | 15.3% | 23x |

- The streaming model shows the first word 0.73 s after speech starts. The pause-based designs show
  nothing until the speaker has finished and paused: the median wait equals the utterance length plus the
  0.5 s pause plus decoding.
- The streaming model pays for that with accuracy: WER 17.8% against 6.8% for Parakeet on the same utterances.
- The streaming model finalizes later (1.49 s after speech ends) because it waits 0.8 s of silence
  before closing a phrase, against 0.5 s for the voice activity detector. Both are settings, not properties.
- All three run several times faster than real time on 2 threads, so none falls behind a live speaker.

A practical reading: show streaming partials to a person who is watching, and replace each phrase with the
batch model's text once the pause arrives. The package exposes both designs; it does not combine them yet.

### Speech synthesis

Twelve human-written AMI summaries (mean 167 words) synthesized sentence by sentence, then transcribed
with Parakeet and scored against the input text.

| Voice | Time to first audio, median (max) | Speed | Round-trip WER |
|---|---|---|---|
| Piper `libritts_r` (default) | 248 ms (688 ms) | 14x real time | 3.1% |
| Piper `amy` | 295 ms (643 ms) | 18x real time | 2.5% |

Time to first audio is the time to synthesize the first sentence, so it grows with the length of that
sentence. Round-trip WER is a check that the speech is complete and intelligible to a recognizer, not a
measure of naturalness.

## 3. Runs that need your machine

Nothing in this section has been measured for this release.

### Real AMI audio

```bash
python benchmarks/ami_prepare.py --annotations $A --setup AMI-diarization-setup --out data/ami
python benchmarks/audio_bench.py asr diar turns score --data data/ami --runs runs/ami --variants headset \
    --asr local:parakeet-tdt-0.6b-v2 local:whisper-base.en --diarizers local:titanet-small@0.5 --out results/ami_audio.json
```

This downloads the headset-mix recordings of the 16 test meetings (about 1 GB), builds references from the
manual transcripts and the pyannote reference segments, and runs the same stages. Every stage caches per
recording, so the run can be interrupted. At the default 2 threads expect one to two hours per local
recognizer for the 9 hours of audio; pass `--threads 8` on a larger machine. Add `deepgram:nova-3` to
`--asr` (needs `DEEPGRAM_API_KEY`; the whole test set is uploaded)
and `pyannote` to `--diarizers` (needs `pyannote.audio` and `HF_TOKEN`) to compare with the hosted and larger
systems. Use `--split dev` in `ami_prepare.py` to tune the clustering threshold on real development audio.

One caveat for reading those results: AMI reference transcripts include every overlapped word, backchannel
and fragment, so WER on the headset mix is high for every system.

### Extraction and judging with a language model

```bash
python benchmarks/extraction_bench.py --annotations $A --backend anthropic --judge --calibrate --dry-run
python benchmarks/extraction_bench.py --annotations $A --backend anthropic --judge --calibrate
```

For the 12 test meetings with a human summary this reports: ROUGE against the abstract; the number of
decisions, action items and open questions per meeting; how many items the quote check dropped; the share of
action items with an owner and a due date; judge scores for faithfulness and coverage on a 1 to 5 rubric; and
precision and recall of extracted action items and decisions against the ones the annotators wrote, matched
on meaning by the judge.

`--calibrate` first tests the judge itself on summaries whose quality is known by construction: the human
summary, its first sentence only (faithful, incomplete), the human summary with one sentence swapped in from
another meeting (one false claim), and the human summary of a different meeting. It reports how often the
judge orders each pair correctly. A judge that scores the swapped summary as faithful, or cannot tell the
truncated one from the full one, should not be trusted on model output, whatever its average scores look
like. The rubric and the checks are in `evals/judge.py`.

The extraction and judge code paths are covered by tests with a scripted model. What a real model does on AMI
is unknown until this is run.

## Threats to validity

- **Synthetic audio.** Discussed above. It affects recognizers and embedding models differently from real
  speech, so even rankings should be confirmed on real audio before a decision that matters.
- **Small samples.** Sixteen five-minute recordings. Intervals are wide where recordings differ (overlap,
  diarization). Differences inside the intervals are not findings.
- **One reference per summary.** ROUGE against a single human abstract penalises valid alternatives.
- **Annotation as ground truth.** The decision and action links are one annotator's judgement.
- **Timing.** Speeds were measured on a shared 2-thread machine and vary by tens of percent between runs.
- **Test-set exposure.** The diarization threshold story above involved looking at test results for two
  settings. No setting in the package was chosen on the test recordings.
