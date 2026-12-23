# Evaluation

![What is measured](figures/evaluation.png)

This page reports every measurement behind the README, how it was made, and what it does not show.
All numbers are in `results/`; each section names its file and the script that wrote it.

The evidence comes in four kinds, kept apart:

1. **AMI annotations.** The human transcripts, speaker segments and summaries alone. No audio, no model.
2. **Real AMI recordings.** Recognition, diarization and speaker attribution on the headset-mix audio of the
   16 test meetings, with the diarization threshold chosen on the 18 development meetings.
3. **Records from a language model.** Claude on the manual transcripts, scored against the human summaries,
   and a check of the LLM judge itself.
4. **AMI re-voiced.** A controlled benchmark with synthetic speech that changes one thing at a time (overlap,
   model size) and measures live-transcription latency and speech synthesis.

Groups 1 and 4 ran on a 2-thread cloud machine without GPU; groups 2 and 3 ran on an 8-thread Linux laptop
with network access (no GPU). Section 5 lists what has not been measured.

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

## 2. Real AMI recordings

Scripts: `benchmarks/ami_prepare.py`, `audio_bench.py`, `paired_asr.py`. Files: `results/ami_audio.json`,
`results/ami_dev_diarization.json`, `results/ami_asr_paired.json`.

The 16 test meetings of the pyannote AMI split, headset mix (the sum of the participants' close-talking
microphones), 8.9 hours. References are the manual transcripts (85,717 words after normalisation)
and the pyannote reference speaker segments, scored inside the official evaluation regions. Local models ran
with `--threads 8` on a Linux laptop CPU; Deepgram Nova-3 ran through its pre-recorded API, and its speed is
the wall-clock time per request including the upload. (The `threads` field in the result files records the
scoring step, not these runs.) The AMI references contain every backchannel, false start and overlapped word,
so WER on this data is high for every system.

### Recognition

![Recognition on real AMI](figures/ami_asr.png)

| System | WER (95% interval) | Substitutions | Deletions | Insertions | Speed |
|---|---|---|---|---|---|
| Deepgram Nova-3 (hosted) | 22.3% (18.3% to 26.0%) | 6.1% | 13.8% | 2.4% | 173x, wall clock incl. upload |
| Parakeet TDT 0.6B v2 (local) | 23.4% (18.9% to 27.6%) | 5.2% | 16.6% | 1.6% | 12.8x on 8 threads |
| Whisper base.en (local) | 30.7% (25.4% to 35.6%) | 8.7% | 20.0% | 2.0% | 7.5x on 8 threads |

Paired over the same meetings (`results/ami_asr_paired.json`):

- Deepgram minus Parakeet: -1.1 points (95% paired interval -1.7 to -0.4); Deepgram was lower on 12 of 16 meetings. A real but small
  difference: Deepgram deletes fewer words and inserts more.
- Whisper base.en minus Parakeet: +7.3 points (95% paired interval +6.2 to +8.2); Whisper was worse on every meeting. The ranking of the local models
  is the same as on synthetic speech.
- The four EN2002 meetings (unscripted, fast, lively) are much harder than the scenario meetings: Parakeet
  33.3% against 17.7%, Deepgram 31.3% against 17.1%.
- Deleted words are 71% of Parakeet's errors: overlapped speech, backchannels and fragments the recognizer
  does not write down. Whisper occasionally loops on fast speech until its token limit, which the runtime logs
  as a warning.

### Diarization, with the threshold chosen on development meetings

![Diarization on real AMI](figures/ami_diarization.png)

The local diarizer estimates the number of speakers by clustering, and the clustering threshold decides how
readily two segments are merged. The 1.0 default (0.5) came from the upstream examples and worked on synthetic
voices. On real meetings it split each person into many clusters, so the threshold was re-chosen on the 18 AMI
development meetings (strict DER) and the test meetings were scored for every value tried:

| Threshold | DER, development | DER, test (strict) | Missed | False alarm | Confusion | DER, test, collar 0.25 s | Speakers found per test meeting |
|---|---|---|---|---|---|---|---|
| 0.5 (1.0 default) | not run | 61.9% | 9.2% | 4.1% | 48.5% | 54.1% | 66.3 |
| 0.7 | 41.8% | 39.4% | 9.2% | 4.1% | 26.1% | 31.2% | 21.4 |
| 0.8 | 32.0% | 30.9% | 9.2% | 4.1% | 17.6% | 23.2% | 12.1 |
| **0.9 (chosen on development, new default)** | 24.9% | 22.7% | 9.2% | 4.0% | 9.5% | 15.4% | 7.2 |
| number of speakers given | not needed | 20.9% | 9.1% | 4.0% | 7.8% | 14.5% | 3.9 |

The true number of speakers is 4 in 15 test meetings and 3 in one. The one-speaker-at-a-time floor on these
meetings is 14.6%.

- 0.9 was the best value on the development meetings (24.9%) and is the new default. On the test
  meetings it gives 22.7% (18.5% to 27.0%), against 61.9% for the old default.
- It is the edge of the range tried, and it still over-counts (about 7 speakers per meeting), so a higher
  value may be better still. That is left for a later sweep on the development meetings.
- Giving the number of speakers gives 20.9%, slightly better than any threshold and independent of it.
- Missed speech (9.2%) is the same at every threshold: it is overlapped speech the segmentation model does not
  assign to a second speaker, and false alarm is the same too. The threshold only moves speaker confusion.
- Diarization ran at about 10x real time on 8 threads.

### Speaker attribution

![Attribution on real AMI](figures/ami_attribution.png)

cpWER with Parakeet as the recognizer:

| Strategy and speaker segments | cpWER (95% interval) | Plain WER of the same output |
|---|---|---|
| Reference speaker segments, word-level | 26.6% (21.4% to 31.5%) | 23.4% |
| Reference speaker segments, per-turn | 23.0% (18.4% to 27.3%) | 23.0% |
| Diarizer, number of speakers given, word-level | 33.2% (26.4% to 40.5%) | 23.4% |
| Diarizer, threshold 0.9, word-level | 33.7% (26.5% to 40.4%) | 23.4% |
| Diarizer, threshold 0.5, word-level | 101.9% (87.5% to 114.1%) | 23.4% |
| Diarizer, threshold 0.5, per-turn | 109.9% (94.1% to 123.4%) | 25.7% |

- With the default diarizer, attribution adds about 10 points to the error (33.7% against 23.4%). Recognition
  errors remain the larger part, but attribution is the part a better diarizer or a known speaker count can fix.
- With reference speaker segments, per-turn transcription beats word-level assignment: per-turn minus
  word-level is -3.6 points (95% paired interval -4.3 to -2.8). Word-level assignment depends on word timestamps lining up
  with segment boundaries, which they often do not around overlaps; per-turn transcription is attributed by
  construction. On synthetic speech the two were not distinguishable.
- With poor segments the order reverses: at threshold 0.5, per-turn minus word-level is
  +8.0 points (95% paired interval +6.2 to +9.6), because every wrong boundary cuts words. The per-turn strategy was not
  run with the 0.9 segments.
- cpWER above 100% at threshold 0.5 is not an error in the metric: with dozens of false speakers, most words sit
  in streams that match no real speaker and count once as missing and once as extra.

## 3. Records from a language model

Script: `benchmarks/extraction_bench.py`. Files: `results/extraction_anthropic.json`,
`results/extraction_rules.json`.

Claude (claude-haiku-5-5) extracted a record from the manual transcript of each of the 12 test meetings that have a
human summary. The same model then served as the judge. Extraction used 258,901 input and 18,096 output
tokens (7 s per meeting); the judge and its calibration used another 731,419 input tokens.

### Against the human summaries

| System (same 12 meetings) | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| First 150 words of the meeting | 0.222 | 0.027 | 0.128 |
| Utterances the annotators linked to their summary | 0.248 | 0.032 | 0.138 |
| Rule-based extractor (this package) | 0.272 | 0.032 | 0.140 |
| Claude (claude-haiku-5-5) | 0.361 | 0.075 | 0.192 |

![Records](figures/extraction.png)

Claude minus the rule-based extractor, ROUGE-1, paired over the 12 meetings: +8.8 points (95% interval
+5.8 to +11.9). Claude's summaries are written, not copied, and they are the only system here that
clearly separates from the trivial baselines. Its summaries averaged 134 words; the extractive systems were
limited to 150.

| Record content | Claude | Rule-based |
|---|---|---|
| Decisions / action items / open questions per meeting | 3.2 / 2.1 / 3.0 | 4.4 / 12.0 / 0.3 |
| Items dropped by the quote check | 0 of 100 | not applicable (rules quote by construction) |
| Action items with an owner / a due date | 60% / 40% | 37% / 2% |

Every item Claude returned quoted its turn correctly, so the repair round never ran. That was on manual
transcripts; on recognized transcripts the quote check has more to do, and that run is listed in section 5.

### Items against the annotators' lists (matched on meaning by the judge)

| Item type | Precision | Recall |
|---|---|---|
| Action items | 0.44 | 0.45 |
| Decisions | 0.62 | 0.34 |

Roughly half of the extracted action items correspond to one the annotators wrote, and the model finds about
half of theirs. Decisions are more precise, but only a third of the annotators' decisions are found. The annotators' lists are short and written
at a coarser grain, so a lower bound on quality rather than a ceiling.

### The judge, checked before it is trusted

The judge scored four controlled variants of each human summary before scoring anything else
(`evals/judge.py`):

| Check | Correct | Ties |
|---|---|---|
| faithfulness: reference > swapped | 100% | 0% |
| faithfulness: reference > corrupted | 67% | 25% |
| coverage: reference > truncated | 92% | 8% |
| coverage: reference > swapped | 92% | 8% |
| faithfulness: truncated > swapped | 100% | 0% |

| Summary judged | Faithfulness (1 to 5) | Coverage (1 to 5) |
|---|---|---|
| Another meeting's human summary | 1.1 | 1.2 |
| Human summary with one false sentence | 2.5 | 2.5 |
| First sentence of the human summary | 4.8 | 1.3 |
| Human summary | 3.4 | 2.8 |
| Claude's summary | 4.2 | 3.7 |

- The judge separates the gross cases: another meeting's summary is always last, and a one-sentence summary is
  faithful but scores low on coverage, as it should.
- It misses a single planted false sentence a third of the time. Faithfulness scores are therefore optimistic.
- It scores Claude's summaries above the human ones. Two explanations fit: the human abstracts were written by
  annotators who also watched the meeting and include context the transcript does not state, and the judge is
  the same model as the writer, which favours its own style. This run cannot separate them; judging with a model
  from another family (`--judge-model`) is the next step.
- It listed at least one unsupported claim in 58% of Claude's summaries.

The defensible numbers in this section are the ones tied to human annotations (ROUGE, item precision and
recall). The judge scores are useful for comparing systems under the same judge, not as absolute quality.

## 4. AMI re-voiced: a controlled audio benchmark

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
| TitaNet-S, threshold 0.5 (the 1.0 default) | 15.0% | 6.3% | 0.5% | 8.2% | 8.8% | 9 of 16 |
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

Both models were best at 0.6 on these four development recordings, but on the test recordings 0.6 was worse
than 0.5 (19.1% against 15.0%). Four recordings were too few to choose a threshold, and the comparison between
embedding models at 0.6 should be read as inconclusive.

The real recordings (section 2) settled the question differently: there 0.5 split every speaker into many
clusters and 0.9 was best on 18 real development meetings, so 0.9 is the default from version 1.1. On these
synthetic voices, which are much more uniform than real ones, the same 0.9 merges almost everyone into one
speaker (1.1 found per recording) and gives 44.0% DER with overlap and 43.4% without, against 15.0% and
15.4% at 0.5. The threshold does not transfer between kinds of audio in either direction; the number of
speakers does (with it given: 14.9% here, 20.9% on real meetings).
The rows above keep threshold 0.5 because that is what the rest of this section was measured with. The
lesson is the general one: tune on data that sounds like the deployment, not on the data that is easy to make.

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
| Word-level, diarizer output (threshold 0.5) | 22.7% (16.7% to 29.2%) | 28.2% (21.6% to 35.5%) |
| Per-turn, diarizer output (threshold 0.5) | 22.9% (16.9% to 29.6%) | 29.0% (22.7% to 36.0%) |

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

## 5. Not measured yet

- **pyannote.audio Community-1.** The `--diarizer pyannote` back end is implemented and unit-tested; it needs
  `pip install pyannote.audio` and a Hugging Face token. On a CPU it is slow for nine hours of audio:
  `python benchmarks/audio_bench.py diar score --data data/ami --runs runs/ami --variants headset --diarizers pyannote`.
- **End to end.** Records extracted from recognized and diarized transcripts rather than manual ones. The
  difference between the two is the honest measure of the whole product.
- **An independent judge.** The judge was the same model as the extractor. Re-run with
  `--judge-model <other model>`; judge outputs are cached per judge model, the extractions are reused.
- **A higher clustering threshold, or none.** 0.9 was the edge of the range tried on the development meetings,
  and the same value merges synthetic voices: a speaker-count estimate that does not depend on one threshold
  would be more robust.
- **Speech separation** for overlapped speech; there is no such stage yet.

## Threats to validity

- **Synthetic audio.** Section 4 uses synthetic speech; the threshold story shows it can mislead a setting
  that real audio then corrects. Its rankings of recognizers did hold on real audio.
- **Small samples.** Sixteen test meetings and twelve summaries. Intervals are wide where meetings differ;
  differences inside the intervals are not findings. Paired intervals are reported where two systems are
  compared on the same meetings.
- **One reference per summary.** ROUGE against a single human abstract penalises valid alternatives, and the
  annotators' item lists are one person's reading of each meeting.
- **Judge bias.** The judge favoured its own model's summaries over the human ones (section 3).
- **Timing.** Speeds come from two different machines (2-thread cloud machine for section 4, 8-thread laptop for
  section 2) and vary by tens of percent between runs. Deepgram's time includes the upload.
- **Test-set exposure.** All diarization thresholds were also scored on the test meetings and are reported, but
  the default was chosen on the development meetings only. Nothing else in the package was set using test data.
