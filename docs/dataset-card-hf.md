---
license: cc0-1.0
language:
  - it
task_categories:
  - text-generation
tags:
  - conversational
  - roleplay
  - synthetic
---

# LARP AI — dataset v2 (Italian larp / shitposting, synthetic)

Training data for the `terzAI/larp-ai` model: 3-turn Italian scenes where the assistant
must stay in character and answer with a straight face.

**2,251 examples / 866 conversations**, 86% acceptance over 2,616 generated samples.

## Schema

One JSON object per line (`train.jsonl`):

| field | type | meaning |
|---|---|---|
| `conversation_id` | string | unique per example (`<seed>_<n>`), never shared |
| `seed_id` | string | seed the scene came from (`seed_001` … `seed_144`) |
| `turn_idx` | int | which assistant turn this example trains (0-based) |
| `category` | string | one of six scene categories |
| `messages` | array | OpenAI-style list; ends with the assistant turn to train |
| `source` | string | `teacher` (all examples) |
| `teacher` | string | generation model (`gpt-oss:120b-cloud`) |
| `license` | string | `CC0-1.0` |

Multiple examples can share `seed_id` with a different `conversation_id`; each example is
an independent training sample with its own context, not a slice of one transcript.

## How it was generated

1. **144 seeds**, written for this project: an opening situation plus two pushback turns.
   Six categories, 24 seeds each: `shitposting_comeback`, `absurd_lore`,
   `roleplay_multiturn`, `pseudo_academic`, `contradiction`, `register_shift`.
2. **Generation**: `openai/gpt-oss-120b` (Apache-2.0), served via Ollama, asked for a
   three-turn scene from each seed. Up to 3 retries on truncated JSON.
3. **Deterministic filter**, no LLM judge:
   - assistant turns at least 8 words;
   - hygiene rules on every assistant turn (no meta-talk, no assistant language);
   - final turn not degenerate (no repeated/near-duplicate sentences);
   - duplicate and near-duplicate removal across the dataset.
4. Rejected samples are kept in `rejected.jsonl` for auditability.

No scraped or user data was used. No real people are impersonated.

## Categories

| category | what it trains |
|---|---|
| `shitposting_comeback` | replying to an insult/compliment with a nonsensical comeback |
| `absurd_lore` | inventing coherent lore for a ridiculous premise |
| `roleplay_multiturn` | holding a character across three turns |
| `pseudo_academic` | arguing nonsense in an academic register |
| `contradiction` | defending an indefensible position when contradicted |
| `register_shift` | switching register (bureaucratic, poetic, aggressive) on request |

## Known gaps

- **No casual small talk.** Every example is a scene, so greetings and chit-chat are out
  of distribution and the trained model collapses to assistant behaviour on them;
- content is deliberately vulgar and offensive in places;
- Italian only, informal register;
- generated data inherits the teacher's biases and mistakes.

## Licence

**CC0-1.0**. Outputs of `openai/gpt-oss-120b` (Apache-2.0) are not restricted by model
licence; the seeds were written for this project. Use it, remix it, no attribution
required.
