#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

python example_run.py \
  --vocab-level high \
  --top-n 10 \
  --max-rounds 3 \
  --oov-ratio-threshold 0.05 \
  --oov-detector-mode api \
  --model-name gpt-5.2 \
  --embedding-model models/jinaai/jina-embeddings-v5-text-nano-text-matching \
  --log-level info \
  --rebuild-index \
  --bus-key sPoMDqvUMHdZDyjbrjDuFgve \
  --text "I have long been fascinated by Australia's unique natural beauty and diverse ecosystems, where golden beaches stretch endlessly and kangaroos roam freely in the wild. The country's reputation for environmental conservation and sustainable way of life deeply aligns with my personal values, inspiring me to experience it firsthand and broaden my global perspective." \
  --task-prompt ""

# Other useful options:
#   --rebuild-index
#   --oov-words heartfelt self sealed
