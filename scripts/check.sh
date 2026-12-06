#!/bin/bash
# check.sh — what CI checks, run locally before committing: lint, formatting, tests.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
