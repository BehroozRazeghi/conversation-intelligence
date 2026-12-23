# Case study: four decisions in a conversation pipeline

This is a short account of the engineering questions that shaped the project and what the measurements said.
It is organised around the four topics that come up whenever this kind of system is discussed: which models,
what to do about people talking over each other, how to know a summary is good, and batch versus real time.
Numbers are from [evaluation.md](evaluation.md), which has the intervals and caveats.

## The problem

A recording of a meeting is the least useful form of what happened in it. What people want afterwards is
small: what was decided, who does what by when, and what is still open. Getting there takes four steps with
different failure modes: recognize the words, work out who said them, extract the outcomes, and show the
reader that the outcomes are real. The last step is the one most systems skip.

The starting point was a 400-line prototype that read existing transcripts, found action items with a few
patterns, and had been evaluated on thirty seconds of audio. Version 1 is a rebuild around measurements on
the AMI Meeting Corpus: real recordings of four-person meetings with human transcripts, speaker labels and
summaries.

## 1. Model choice

The constraint was a pipeline that runs on a laptop CPU with nothing leaving the machine, with hosted models
as an option. That ruled out a PyTorch stack for the default path and led to one ONNX runtime (sherpa-onnx)
for recognition, voice activity, speaker segmentation and embeddings.

On the 16 AMI test meetings (8.9 hours of real audio):

| System | WER | Speed |
|---|---|---|
| Deepgram Nova-3 (hosted) | 22.3% | 173x, including upload |
| Parakeet TDT 0.6B v2 (local, default) | 23.4% | 12.8x on an 8-thread laptop |
| Whisper base.en (local) | 30.7% | 7.5x |

The hosted model was better, but by 1.1 points (95% paired interval 0.4 to 1.7): a real difference, and a small
one next to what overlap and diarization cost. For a team that cannot send meeting audio to a third party, the
local default gives up very little accuracy. Whisper base.en was worse than Parakeet on every meeting.

A second property decided the local default as much as the error rate: Parakeet returns a time for every word,
and assigning words to speakers needs word times. A model choice in a pipeline is a choice about interfaces as
well as accuracy.

The diarizer taught the harder lesson about choosing settings. Its clustering threshold was first tuned on
synthetic speech, where the default of 0.5 worked well. On real meetings the same setting found 66 speakers in
four-person meetings, a DER of 61.9%. Re-tuning on 18 real development meetings moved the default to 0.9 and the
test DER to 22.7%; giving the number of speakers gives 20.9%. Synthetic voices are more consistent than real
ones, so a threshold that separates them splits real people; and the other way round, the 0.9 that suits real
meetings merges the synthetic voices into a single speaker. A fixed threshold does not transfer between kinds
of audio, while the number of speakers, when known, works on both. The rules that came out of it: tune on data
that sounds like the deployment, choose on development data, report every value tried on the test set, and
ask the user for the speaker count when they have it. The CLI now prints the estimated count after every run.

## 2. Overlapping speakers

In the AMI test meetings 14.6% of speech time has two or more people talking, and in the liveliest meeting
30%. That number sets a floor before any model runs: a diarizer that outputs one speaker at a time cannot
score better than 14.6% DER under strict scoring. The same output scores 9.5% with the common 0.25 s collar and
0% when overlap is excluded from scoring. Published DER numbers differ in these conventions, so the project
reports strict DER and states the convention every time.

Overlap hurts recognition first. On real meetings 71% of Parakeet's errors are deleted words: the recognizer hears
a mixture and writes down one voice. The controlled benchmark isolates the effect: the same words re-spoken with
and without the original overlaps gave 7.6% and 19.0% WER, almost all of the difference in deletions.

Then it hurts attribution. With reference speaker segments, speaker-attributed error (cpWER) on real meetings is
close to plain WER; with the diarizer it is 33.7% against 23.4%. About a third of the words in the final
transcript are either wrong or credited to the wrong person; recognition causes most of it and attribution adds
about ten points.

How the words are attributed matters too, and the answer depends on the segments. With accurate segments,
transcribing each speaker turn on its own was 3.6 points better than assigning words by their timestamps, because
word timestamps and segment boundaries disagree around overlaps. With poor segments it was 8.0 points worse,
because every wrong boundary cuts words. So the recommended configuration is per-turn transcription where segments are
reliable (one speaker per channel) and word-level assignment after model-based diarization.

Two design consequences beyond the settings:

- If the number of speakers is known, say so (`--speakers`); it gave the lowest diarization error and removes the
  threshold from the question.
- Speaker labels in the UI are editable and every extracted item links to its audio, because attribution is the
  least reliable part of the output and the user must be able to check it quickly.

There is no speech separation stage. It is the obvious next step for overlapped speech and it is listed as a
limitation rather than implied.

## 3. Summary evaluation

Three ways of evaluating a meeting summary were used, and each was tested before being relied on.

**Word overlap with a human summary (ROUGE).** Cheap and repeatable, and weak on this data: on 142 AMI meetings,
even the utterances the annotators linked to their own summary reach only ROUGE-1 0.241, close to the first 150
words of the meeting (0.214). Written summaries share few word sequences with what was said. On the 12 test
meetings with summaries, Claude (claude-haiku-5-5) reached 0.361 against 0.272 for the rule-based extractor, a paired gain
of 8.8 points (95% interval 5.8 to 11.9): the only system that clearly separates from the trivial baselines.

**Checks in code.** Every decision, action item and open question must cite a turn and quote it, and the quote
is checked against the transcript; failures get one repair request and are then dropped. On manual transcripts
none of Claude's 100 items failed. The check does not show an item is right; it makes every item cheap to verify,
and it will matter more on recognized transcripts, where the words are less clean.

**A model as judge, checked first.** The judge scores faithfulness and coverage on a written rubric and must
list unsupported claims and missing points. Before trusting it, the project runs it on summaries of known
quality. Claude as judge always ranked another meeting's summary last and gave a one-sentence summary high
faithfulness and low coverage, as it should. But it caught a single planted false sentence only 67% of the time,
and it scored its own summaries (4.2 faithfulness) above the human ones (3.4). Without the calibration
step, the headline would have been "the model writes better summaries than people". With it, the judge scores
are reported only as relative, and the claims rest on the numbers tied to human annotation: ROUGE, and
action items that match the annotators' list with precision 0.44 and recall 0.45.

The rule-based baseline is poor on real meetings: cue phrases find annotated decisions with precision
0.11 and action items with precision 0.04. It stays as the offline fallback, not the product.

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

For voice output the equivalent number is time to first audio: 248 ms with the local voice when the text is
synthesized sentence by sentence. Synthesizing the whole briefing first would make the listener wait for all of
it.

The batch path has the opposite concern, throughput. On real meetings with 8 threads, recognition ran at about
13x and diarization at about 10x real time, so an hour-long meeting is processed in roughly ten minutes
on a laptop. The server queues meetings instead of running them concurrently, because the models already use
every core.

## What I would do next

1. Run the records end to end, from recognized and diarized transcripts, and measure how much of the quality
   on manual transcripts survives.
2. Judge with a model from another family to separate judge bias from real quality differences.
3. Add a speech separation or overlap-aware recognition stage; deletions in overlapped speech are the largest
   single source of recognition error.
4. Combine the two live designs: streaming partials replaced by batch finals at each pause.
5. Estimate the number of speakers without a fixed threshold (for example from the eigenvalue gap of the
   affinity matrix), and benchmark pyannote Community-1 against the local diarizer.
