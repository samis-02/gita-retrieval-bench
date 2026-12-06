# gita-retrieval-bench

**A labelled retrieval benchmark over the Bhagavad Gītā, and the measurements behind serving a
35B mixture-of-experts model on one 16 GB consumer GPU.** It is the engineering half of a
private Gītā guidance app: given what someone is going through, find the verses that speak to
it, on local models.

## What is here

| Path | What it is |
|---|---|
| `resources/gita_besant_1922.jsonl` | The corpus: 701 verses of Annie Besant's 1922 translation, each with its Sanskrit. Public domain; `gita_besant_1922.provenance.json` records the source, the licence reasoning and every correction |
| `scripts/besant_corpus.py` | Rebuilds the corpus from Wikisource's page-by-page transcription of the 1922 scan |
| `tests/eval_set.json` | The test set: 50 questions in everyday words, each labelled with 4 to 12 verses a good answer could use, 313 labels in all, each with a one-line reason |
| `gita_bench/` | BM25 keyword search, exact cosine search, and the diversity filter |
| `scripts/retrieval_eval.py` | The harness: hit@5 for each retrieval method |
| `scripts/embed.sh`, `scripts/llm.sh` | The embedding and generation servers (llama.cpp's `llama-server`), every flag with the measurement behind it |
| `scripts/bench/` | The GPU tools: the expert-offload sweep, the real-server memory check, the stability soak |

## Retrieval: how often a labelled verse is among the five

An answer is written from five verses. Each method ranks the corpus; the diversity filter takes
its best 15, keeps at most 2 from any chapter (neighbouring verses tend to say the same thing),
and keeps 5. A question is a **hit** when one of its labelled verses is among those five.

| Method | hit@5 | hit@8 | hit@15 |
|---|---|---|---|
| `bm25-translation`: BM25 over each verse's translation | **3 of 50** | 4 | 7 |
| `bge-question`: bge-base-en-v1.5 vectors, the question as written against each translation | **6 of 50** | 9 | 15 |

Measured from this repo on 2026-12-06, on the desktop below, llama.cpp build 12530:

```bash
scripts/embed.sh                                   # in another terminal
scripts/retrieval-eval.sh -m bm25-translation bge-question
```

Both match the app's own figures of the same day (3 of 50 and 6 of 50), where vectors sat in
ChromaDB's approximate index. This repo replaces ChromaDB with an exact scan of all 701 vectors
in plain Python: embedding the corpus takes 13.5 s on 4 CPU cores, and the 50 questions, each
embedded and scanned, 1.6 s. The top-15 lists agree with ChromaDB's for 49 of 50 questions, and
749 of the 750 verses are shared. BM25's lists are identical.

The numbers are low because the questions speak modern English ("my manager takes credit for
my work"), and Besant writes "thy business is with the action only". Two results from the
private app, whose prompts stay private:

- **A drafted answer as the query (HyDE):** a local model (Qwen3.6-35B-A3B) first drafts a short
  reply, and the search embeds the draft instead of the question. 37 of 150 answers over three
  rounds, 12.3 a round against 6 without the draft. The draft speaks the verses' language.
- **Claude naming verses:** Claude Haiku 5.5 names 15 references from its own knowledge of the
  Gītā, the corpus drops any it does not hold, and the same filter keeps 5. 48 of 50.

A miss is not a bad answer: the labels list verses that fit, not every verse that fits.

## Model serving on an RTX 5070 Ti (16 GB)

Qwen3.6-35B-A3B at Q4_K_M is a 19.7 GiB file for a card with 15,831 MiB usable. It is a
mixture-of-experts model: each layer holds 256 experts and uses 8 a token. So the experts, not
attention, are what goes to system memory: `-ngl 99` puts every layer on the card, and
`-ncmoe N` moves the experts of the first N layers back to RAM.

| Split | Writing | Reading |
|---|---|---|
| Whole layers off the card: `-ngl 26` | 46.7 tokens/s | 1871 tokens/s |
| Experts only: `-ngl 99 -ncmoe 16` | 101.5 tokens/s | 2150 tokens/s |

A lower N keeps more experts on the card, which is faster, until memory runs out:

| `-ncmoe` | Reading (pp512) | Writing (tg128) | Peak memory |
|---|---|---|---|
| 28 | 1659 tokens/s | 77.0 tokens/s | 8,824 MiB |
| 24 | 1760 | 81.7 | 10,637 |
| 20 | 1954 | 92.5 | 12,366 |
| 16 | 2150 | 101.5 | 14,266 |
| 12 | out of memory | | 15,377 |

*Both tables: `llama-bench`, 2026-08-26, llama.cpp build 9294; the sweep is
`scripts/bench/llm-bench-sweep.sh`.*

`llama-bench` reserves a tiny context, so it understates memory. `scripts/bench/llm-server-check.sh`
starts the real server at the real context and reads a 6,481-token prompt; on build 12530
(2026-11-21) the server at `scripts/llm.sh`'s flags held 13,626 MiB, read at 3,497 tokens/s and
left 1,512 MiB spare against a target of 1,500. `scripts/llm.sh` keeps every such figure beside
its flag.

### Stability: a GPU hang, and what prevents it

The card hung twice under long agent-style loads (NVIDIA Xid 8: the driver's watchdog kills a
GPU job that stops making progress for 7 seconds). `scripts/bench/gpu-soak.sh` replays the same
seeded load each run, so speeds compare turn by turn. Swift 1.5 (a Qwen3.8-27B fine-tune) with
multi-token prediction, 28k context, 2026-10-21:

| Clock offsets (core / memory) | CUDA graphs | Ran | Result | Writing (floor / mean) |
|---|---|---|---|---|
| +395 / +1864 MHz | on | 1.4 min | hung (Xid 8) | 111.5 / 114.6 tokens/s, two turns |
| +395 / +1864 MHz | off | 25 min, 52 turns | clean | 96.5 / 111.2 |
| stock | on | 20 min, 40 turns | clean | 95.2 / 106.9 |

The hang needed both the overclock and CUDA graphs (llama.cpp replaying one token's recorded GPU
work); graphs off kept all of the overclock's speed. At the observed rate, a clean 25 minutes
happens by chance about 9% of the time, so each clean run is evidence, not proof.

Power limit, same model at 64k context, graphs off, 15 minutes each, 28 matching turns
(2026-10-21):

| Power limit | Draw (mean) | Core clock | Peak temp | Writing (floor / mean) | Reading (floor / mean) |
|---|---|---|---|---|---|
| 300 W | 297 W | 2557–3210 MHz | 78 °C | 89.6 / 98.5 tokens/s | 1388 / 1550 tokens/s |
| 250 W | 248 W | 2550–3007 MHz | 72 °C | 89.6 / 96.1 | 1358 / 1512 |

250 W costs 2.4% speed for 16% less power and 6 °C. The soak logs do not print the llama.cpp
build; by date it was build 11524.

*The desktop: Intel i7-12700KF, RTX 5070 Ti 16 GB on driver 580, 32 GB RAM, Ubuntu.*

## Running it

Needs [uv](https://docs.astral.sh/uv/). The BM25 method and the tests need nothing else:

```bash
scripts/check.sh                 # ruff, formatting, tests: what CI runs
scripts/retrieval-eval.sh        # BM25 over the 50 questions
```

`bge-question` needs a llama.cpp build and the bge-base-en-v1.5 GGUF
(`CompendiumLabs/bge-base-en-v1.5-gguf`, file `bge-base-en-v1.5-f16.gguf`). `scripts/embed.sh`
finds them through `LLAMA_SERVER` and `MODELS_DIR`; the harness finds the server through
`EMBEDDING_URL` (default `http://127.0.0.1:8081/v1`), so any OpenAI-compatible embeddings
endpoint works. The GPU tools read `LLAMA_SERVER`, `LLAMA_DIR`, `BENCH_DIR` and `PROMPT_FILE`;
each script's header says what it does and needs.

## Licence

The code is MIT ([LICENSE](LICENSE)). Besant's translation is in the public domain; the
provenance file gives the reasoning.
