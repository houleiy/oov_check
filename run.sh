#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

python example_run.py \
  --vocab-level high \
  --top-n 5 \
  --max-rounds 3 \
  --oov-detector-mode api \
  --model-name gpt-5.2 \
  --log-level info \
  --bus-key sPoMDqvUMHdZDyjbrjDuFgve \
  --oov-words roam aligns firsthand\
  --text "I have long been fascinated by Australia's unique natural beauty and diverse ecosystems, where golden beaches stretch endlessly and kangaroos roam freely in the wild. The country's reputation for environmental conservation and sustainable way of life deeply aligns with my personal values, inspiring me to experience it firsthand and broaden my global perspective." \
  --task-prompt ""
