#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

python example_run.py \
  --vocab-level junior \
  --top-n 20 \
  --max-rounds 3 \
  --oov-ratio-threshold 0.05 \
  --oov-detector-mode api \
  --model-name gpt-5.2 \
  --log-level info \
  --bus-key sPoMDqvUMHdZDyjbrjDuFgve \
  --oov-words heartfelt self sealed \
  --text "During the coming-of-age ceremony, each student wrote a heartfelt letter to their future self, expressing hopes and dreams, and these letters were carefully sealed and stored in the school library, to be opened again in five years." \
  --task-prompt ""






