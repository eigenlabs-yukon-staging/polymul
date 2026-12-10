#!/usr/bin/env bash
# Yukon benchmark: correctness gate -> metered WORK -> scoring/score.json.
# Fails closed: any failure exits nonzero and writes no score file.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
rm -f scoring/score.json

# A fresh run seed: the metered pairs and the extra correctness pairs are drawn
# from it, so no submission can know its scored inputs in advance.
POLYMUL_RUN_SEED="$(od -An -N8 -tx8 /dev/urandom | tr -d ' \n')"
export POLYMUL_RUN_SEED
echo "run seed: $POLYMUL_RUN_SEED"

echo "== contract =="
if grep -rqE '#\[\s*global_allocator\s*\]' src/algorithm/; then
  echo "INVALID: src/algorithm/ must not declare a #[global_allocator]"; exit 1
fi

echo "== correctness gate (native: synthetic tests + fresh random pairs) =="
if ! timeout 900 cargo test --release --locked >/tmp/polymul_test.log 2>&1; then
  echo "INVALID: correctness tests failed"; tail -n 40 /tmp/polymul_test.log; exit 1
fi
grep -E "test result" /tmp/polymul_test.log

echo "== native fixed-corpus check =="
cargo build --release --locked --quiet
./target/release/polymul eval >/tmp/polymul_eval.log 2>&1 || true
if grep -q "FAIL!" /tmp/polymul_eval.log || ! grep -q "pair_31" /tmp/polymul_eval.log; then
  echo "INVALID: native fixed-corpus check failed"; cat /tmp/polymul_eval.log; exit 1
fi
echo "32/32 fixed pairs exact"

echo "== metered WORK (wasm, fresh pairs, outputs checked against the reference) =="
timeout 900 bash scripts/measure-complexity.sh | tee /tmp/polymul_work.log
WORK="$(sed -n 's/^WORK: \([0-9][0-9]*\).*/\1/p' /tmp/polymul_work.log)"
if [ -z "$WORK" ]; then echo "INVALID: no WORK reported"; exit 1; fi

python3 - "$WORK" "$POLYMUL_RUN_SEED" <<'PY'
import json, sys
work, seed = int(sys.argv[1]), sys.argv[2]
json.dump({"score": work,
           "metrics": {"work": work, "work_per_multiply": round(work / 16, 2),
                       "pairs_metered": 16, "run_seed": seed}},
          open("scoring/score.json", "w"))
print(f"SCORE: {work}")
PY
