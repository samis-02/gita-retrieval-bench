#!/bin/bash
# secret-scan.sh — scan the whole git history for committed secrets with gitleaks.
#   scripts/secret-scan.sh            scan every commit (what CI runs)
#   scripts/secret-scan.sh --staged   scan only staged changes (the pre-commit hook)
# Downloads one pinned gitleaks release on first use and checks its SHA-256 before running it.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION=8.30.1
SHA256=551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb # linux_x64 tarball
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/gita-retrieval-bench/gitleaks-$VERSION"
BIN="$CACHE/gitleaks"

if [[ "$(uname -s)-$(uname -m)" != "Linux-x86_64" ]]; then
  echo "secret-scan.sh supports Linux x86_64 only (CI and the desktop)." >&2
  exit 1
fi

if [[ ! -x "$BIN" ]]; then
  mkdir -p "$CACHE"
  tarball="$CACHE/gitleaks.tar.gz"
  curl -sSfL -o "$tarball" \
    "https://github.com/gitleaks/gitleaks/releases/download/v$VERSION/gitleaks_${VERSION}_linux_x64.tar.gz"
  echo "$SHA256  $tarball" | sha256sum --check --quiet
  tar -xzf "$tarball" -C "$CACHE" gitleaks
fi

if [[ "${1:-}" == "--staged" ]]; then
  exec "$BIN" git --pre-commit --staged --redact --no-banner .
fi
exec "$BIN" git --redact --no-banner .
