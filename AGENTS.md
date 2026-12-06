# gita-retrieval-bench — agent briefing

A public showcase: the retrieval benchmark and model-serving measurements from a private Gītā
app. The README is the whole story; read it first.

## What must never enter this repo

- **Anything from the private app** beyond what is here: its prompts (the HyDE draft, the
  verse-recall prompt), its server, accounts, pricing or plans, its phone app, its docs and its
  git history. Results from it appear as scores and one-sentence descriptions only.
- **Any Gītā text but Besant's 1922 translation.** Another, copyrighted text existed in the
  private app; it must not appear here in any form, not even a verse.
- **A secret, or a path under a home folder.** Paths go through environment variables with
  `$HOME` defaults.

## Rules

- **Every number in the README was measured from this repo,** or says where and when it was
  measured. A changed method or corpus means a new run and a new date.
- **Run pipelines from the `.sh` scripts,** one simple command per shell call; never bare
  `python3` (it lacks the dependencies): `uv run` or the scripts.
- **Dependencies are pinned exactly,** with `uv.lock`'s hashes and a 7-day cooldown
  (`pyproject.toml`'s header says how to upgrade); GitHub Actions to commit SHAs; gitleaks to a
  SHA-256.
- **Tests with every change;** `scripts/check.sh` is what CI runs. Only the embedding server is
  faked.
- `scripts/secret-scan.sh` scans the whole history before any push.

## Scripts

| Script | What it does |
|---|---|
| `check.sh` | ruff, formatting, pytest |
| `retrieval-eval.sh` | hit@5 of `bm25-translation` and `bge-question`; the second needs `embed.sh` running |
| `embed.sh`, `llm.sh` | the embedding (CPU, :8081) and generation (GPU, :8080) servers |
| `besant_corpus.py` | rebuilds `resources/` from Wikisource |
| `secret-scan.sh` | gitleaks over the history, or `--staged` |
| `bench/llm-bench-sweep.sh`, `bench/llm-server-check.sh`, `bench/gpu-soak.sh` | the GPU measurements in the README |
