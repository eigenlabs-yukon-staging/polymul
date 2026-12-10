#!/usr/bin/env bash
# Yukon setup: install the pinned Rust toolchain (rust-toolchain.toml) with the
# wasm32 target, and pre-build the frozen meter so the benchmark step only
# compiles the candidate.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v rustup >/dev/null 2>&1; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi
rustup show active-toolchain || rustup toolchain install
rustup target add wasm32-unknown-unknown
rustc --version
( cd metrics && cargo build --release --locked --quiet -p polymul-fuel-meter )
echo "setup OK"
