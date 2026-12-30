#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ref=${1:-PatchTST}
python run.py train --data "${DATA:-data/example.csv}" --capacity "${CAPACITY:-1}" \
  --models PatchTST TimeMixer iTransformer DLinear TimeXer TimesNet \
  --reference "$ref" --horizons 16 48 96 --epochs "${EPOCHS:-1}" --out "${OUT:-runs/all_$ref}"
