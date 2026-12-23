# Dependency and model licences

This project is licensed under Apache-2.0. The table lists what it uses at run time. Licences are as stated by
each publisher when this release was prepared; check the linked project before commercial use.

## Python packages

| Package | Used for | Licence | Installed by |
|---|---|---|---|
| NumPy | arrays, metrics | BSD-3-Clause | core |
| sherpa-onnx (with ONNX Runtime) | local recognition, diarization, VAD | Apache-2.0 (ONNX Runtime: MIT) | `speech` |
| soundfile (libsndfile) | audio decoding | BSD-3-Clause (libsndfile: LGPL-2.1) | `speech` |
| soxr (libsoxr) | resampling | LGPL-2.1 | `speech` |
| piper-tts | local speech synthesis | **GPL-3.0** | `tts` |
| FastAPI, Uvicorn, Pydantic, python-multipart | HTTP API | MIT, BSD-3-Clause, MIT, Apache-2.0 | `api` |
| anthropic, openai | language-model clients | MIT, Apache-2.0 | `llm` |
| matplotlib | figures | Matplotlib licence (BSD-style) | `figures` |
| pytest, httpx | tests | MIT, BSD-3-Clause | `test` |

`piper-tts` is GPL-3.0. It is an optional extra, imported only by `tts.py` when local synthesis is requested,
and is not part of the `all` extra. If GPL software cannot be used in your setting, leave the `tts` extra out
and use the ElevenLabs back end or no speech output.

pyannote.audio (MIT) is supported as an optional diarization back end but is not declared as a dependency; its
pretrained pipelines have their own terms on Hugging Face.

## Models

Downloaded on demand from the sherpa-onnx release pages; none are redistributed in this repository.

| Model | Role | Publisher | Licence |
|---|---|---|---|
| Parakeet TDT 0.6B v2 | recognition (default) | NVIDIA | CC BY 4.0 |
| Whisper tiny.en, base.en | recognition | OpenAI | MIT |
| Moonshine base | recognition | Useful Sensors | MIT |
| Streaming Zipformer (2023-06-26) | live recognition | k2-fsa | Apache-2.0 |
| Silero VAD | voice activity | Silero | MIT |
| pyannote segmentation 3.0 | speaker segmentation | CNRS (pyannote) | MIT |
| TitaNet-S | speaker embeddings (default) | NVIDIA | CC BY 4.0 |
| WeSpeaker ResNet34 (VoxCeleb) | speaker embeddings | WeSpeaker | CC BY 4.0 |
| ERes2Net (VoxCeleb) | speaker embeddings | 3D-Speaker | Apache-2.0 |
| Piper `libritts_r` voice | synthesis (default) | Piper, trained on LibriTTS-R | CC BY 4.0 (training data) |
| Piper `amy` voice | synthesis | Piper, from Mimic 3 voices | see the voice's model card |

## Data

| Dataset | Used for | Licence |
|---|---|---|
| AMI Meeting Corpus, manual annotations | benchmarks | CC BY 4.0 |
| pyannote AMI-diarization-setup | reference speaker segments and data splits | MIT |

AMI citation: J. Carletta et al., "The AMI Meeting Corpus: A Pre-announcement", MLMI 2005.
