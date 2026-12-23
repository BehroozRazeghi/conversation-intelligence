# Case study: four decisions in a conversation pipeline

This is a short account of the engineering questions that shaped the project and what the measurements said.
It is organised around the four topics that come up whenever this kind of system is discussed: which models,
what to do about people talking over each other, how to know a summary is good, and batch versus real time.
Numbers are from [evaluation.md](evaluation.md); read its caveats before quoting them, in particular that the
audio benchmark uses synthetic speech.

## The problem

A recording of a meeting is the least useful form of what happened in it. What people want afterwards is
small: what was decided, who does what by when, and what is still open. Getting there takes four steps with
different failure modes: recognize the words, work out who said them, extract the outcomes, and prove to the
reader that the outcomes are real. The last step is the one most systems skip.

The starting point was a 400-line prototype that read existing transcripts, found action items with a few
patterns, and had been evaluated on thirty seconds of audio. Version 1.0 is a rebuild around measurements.

## 1. Model choice

The constraint was a pipeline that runs on a laptop CPU with nothing leaving the machine, with hosted models
as an option. That ruled out a PyTorch stack for the default path and led to one ONNX runtime (sherpa-onnx)
for recognition, voice activity, speaker segmentation and embeddings.

Four local recognizers were compared on the same audio:

| Model | WER, no overlap | Speed on 2 threads |
|---|---|---|
| Parakeet TDT 0.6B v2 | 7.6% | 8.8x |
| Whisper base.en | 11.0% | 6.2x |
| Moonshine base | 13.7% | 14.7x |
| Whisper tiny.en | 14.1% | 13.0x |

Parakeet won on accuracy and was faster than Whisper base.en, so the usual accuracy-for-speed trade only
appears against the two small models. A second property decided the default as much as the error rate:
Parakeet returns a time for every word, and assigning words to speakers needs word times. A model choice in a
pipeline is a choice about interfaces as well as accuracy.

What was not done: a comparison with Deepgram Nova-3 or with larger Whisper models, because the benchmark
machine had no access to them. The back ends exist and the benchmark script takes them as arguments. Until
that run exists, the claim is "best of four small local models on synthetic audio", nothing wider.

A smaller lesson came from diarization. The clustering threshold tuned on four development recordings (0.6)
did worse on the test recordings than the default (DER 19.1% against 15.0%). The default was kept and
the failed tuning is in the evaluation. Tuning on too little data is worse than not tuning.

## 2. Overlapping speakers

In the AMI test meetings 14.6% of speech time has two or more people talking, and in the liveliest
meeting 30%. That number sets a floor before any model runs: a diarizer that outputs one speaker at a
time cannot score better than 14.6% DER under strict scoring. The same output scores 9.5% with the
common 0.25 s collar and 0% when overlap is excluded from scoring. Published DER numbers differ in these
conventions, so the project reports strict DER and states the convention every time.

Overlap hurts recognition more than diarization. With about 10% of speech overlapped, Parakeet's WER went
from 7.6% to 19.0%, almost all of it deleted words: the recognizer hears a mixture and transcribes one
voice. The segmentation model, in contrast, does mark overlapping speakers, and its missed speech stayed below
the one-speaker floor.

The more surprising result was where "who said what" fails. With perfect speaker segments, speaker-attributed
error equals plain word error (7.6%). With the real diarizer it is 22.7%, on audio with no overlap
at all. The words are right and the names are wrong, because the diarizer confuses similar voices in short
turns and often miscounts the speakers. Two design consequences:

- If the number of speakers is known, say so (`--speakers`): it made the result independent of the clustering
  threshold. If the recording has one party per channel, use the channels and skip the model.
- Speaker labels in the UI are editable and every extracted item links to its audio, because attribution is
  the least reliable part of the output and the user must be able to check it quickly.

There is no speech separation stage. It is the obvious next step for overlapped speech and it is listed as a
limitation rather than implied.

## 3. Summary evaluation

Three ways of evaluating a meeting summary were considered, and each was tested before being relied on.

**Word overlap with a human summary (ROUGE).** Cheap and repeatable. On 142 AMI meetings, an extractive
summary scores ROUGE-1 0.252; the first 150 words of the meeting score 0.214; and the utterances that the
human annotators linked to their own summary score 0.241. When an oracle cannot separate itself from a
trivial baseline, the metric is not measuring summary quality on this data. ROUGE is kept as a regression
signal and not used to claim quality.

**Checks in code.** Every decision, action item and open question from the language model must cite a turn
and quote it, and the quote is checked against the transcript. This does not evaluate the summary; it bounds
one failure mode (items with no source) at zero and makes every other error cheap for a person to find. The
count of dropped items is reported with every record.

**A model as judge.** A rubric with two separate scores, faithfulness and coverage, and a requirement to list
unsupported claims and missing points so that a score can be audited. A judge is a model with its own
errors, so the project includes a calibration step: run the judge on summaries of known quality (the human
one, a truncated one, one with a planted false sentence, one from another meeting) and check that it orders
them correctly before believing anything it says about model output.

The honest status: the judge and its calibration are implemented and tested with a scripted model, and have
not been run with a real one, because the benchmark machine had no model access. The rule-based baseline was
measured instead, and it is poor: cue phrases find decisions with precision 0.11 and action items with
precision 0.04 on real meetings. That result is the argument for the language-model extractor; it is
not evidence that the extractor is good.

## 4. Batch versus real time

The same recognizer cannot be both immediate and accurate, because accuracy comes from context the speaker
has not produced yet. Two designs were built behind one interface and measured on the same utterances:

| Design | First word after speech starts | WER |
|---|---|---|
| Streaming transducer | 0.73 s | 17.8% |
| Wait for a pause, then the batch model | 5.2 s | 6.8% |

A person watching a transcript appear needs the first row. A system that files action items needs the second.
The pause-based design is batch processing in small pieces: its latency is the length of the phrase, which no
faster model can remove.

Measuring this needed a decision of its own. Replaying audio in real time would make the benchmark take as
long as the audio. The simulator instead advances a virtual clock: each 100 ms block arrives at its audio
time, costs its measured compute time, and cannot start before the previous block finished. That reproduces
the queueing a live user would see and runs as fast as the model.

For voice output the equivalent number is time to first audio: 248 ms with the local voice when the
text is synthesized sentence by sentence. Synthesizing the whole briefing first would make the listener wait
for all of it.

The batch path has the opposite concern, throughput: the default pipeline processes the example recording at
about six times real time on two CPU threads with a peak of 1.5 GB of memory, and the server queues meetings
instead of running them concurrently, because the models already use every core.

## What I would do next

1. Run the real-audio benchmark and the language-model extraction benchmark, and replace the synthetic
   numbers where they disagree.
2. Add a speech separation or overlap-aware recognition stage and measure it against the 19.0% overlap WER.
3. Combine the two live designs: streaming partials replaced by batch finals at each pause.
4. Tune the clustering threshold on real development audio with enough recordings to trust the choice.
