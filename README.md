# LARP AI

A small Italian model for chatting nonsense. It stays inside a scene, answers
with confidence even when it is wrong, and never explains that it is a model.
It is an experiment for fun, not an assistant.

**Model and weights:** https://huggingface.co/overbloom/larp-ai

## What it does

- `ciao` opens an invented scene instead of a greeting
- flat questions get confident, often wrong answers
- register: Italian WhatsApp slang, contemporary settings, no fantasy by default

It was fine-tuned **strictly on Italian examples**. The base model is
multilingual, but LARP AI answers in Italian by default. It is not a reliable
bilingual chatbot.

## Quickstart

Download the model from Hugging Face, then from that folder:

```bash
ollama create larp-ai -f Modelfile
ollama run larp-ai
```

Recommended, with the chat wrapper (local filter, no external calls):

```bash
python chat.py
```

`chat.py` and `guard.py` use only the Python standard library and talk to
`127.0.0.1:11434`. They work offline once Ollama and the model are installed.

## What it is not

Not an assistant, not aligned, not reliable. It can be vulgar and offensive on
purpose. There is no guaranteed guardrail: the raw model can invent facts about
real tragedies, and the wrapper filter is pattern-based — typos and paraphrases
get through. Do not use it for serious information.

## Model

| | |
|---|---|
| Base | Qwen/Qwen3-1.7B (Apache-2.0) |
| Parameters | 1.74 B |
| Adapter | LoRA r=16, 17.4 M trainable parameters |
| Training | SFT, QLoRA nf4, RTX 3060 12 GB |
| Data | synthetic Italian, CC0-1.0 |
| Weights | Apache-2.0 |

The release bundle on Hugging Face contains the adapter, a portable Modelfile,
the GGUF (1.06 GB) and the local chat wrapper. Model files stay on Hugging Face;
this repository holds code, documentation and links only.

## Documentation

- [Model card](docs/model-card.md) — training data, evaluation, known defects
- [Dataset design](docs/specs/2026-10-19-p1-dataset-design.md)
- [Release checklist](docs/specs/2026-10-19-legal-release-checklist.md)

## License

Apache-2.0. Derivative of Qwen/Qwen3-1.7B (Apache-2.0); NOTICE included.
Training data is released under CC0-1.0.
