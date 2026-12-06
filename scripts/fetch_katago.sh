#!/usr/bin/env bash
# Install what src/aicup/humansl.py needs. Safe to rerun: anything already in place is checked and left alone.
#   scripts/fetch_katago.sh            KataGo repo at the pinned commit, migrated HumanSL checkpoint
#   scripts/fetch_katago.sh --engine   also the analysis engine and models for make_humansl_truth.py
# KATAGO_DIR (default /tmp/$USER/katago), KATAGO_ENGINE_DIR (default /tmp/$USER/katago-engine),
# PYTHON (must have torch; default python3).
set -euo pipefail

COMMIT=d91ea855110dae533f0aada947b2b7d78cc8a4e1
RELEASES=https://github.com/lightvector/KataGo/releases/download
CKPT_URL=$RELEASES/v1.15.0/b18c384nbt-humanv0.ckpt
CKPT_SHA=84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27
ENGINE_URL=$RELEASES/v1.18.1/katago-v1.18.1-eigenavx2-linux-x64.zip
ENGINE_SHA=33e79780dbe3bf6ee859e16f64952cdfc90f7210c8f71ad978ffcba85ad20d79
HUMAN_URL=$RELEASES/v1.15.0/b18c384nbt-humanv0.bin.gz
HUMAN_SHA=637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5
MAIN_URL=https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz
MAIN_SHA=9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d

KATAGO_DIR=${KATAGO_DIR:-/tmp/$USER/katago}
ENGINE_DIR=${KATAGO_ENGINE_DIR:-/tmp/$USER/katago-engine}
PYTHON=${PYTHON:-python3}
REPO=$KATAGO_DIR/KataGo
CKPT=$KATAGO_DIR/b18c384nbt-humanv0.ckpt

fetch() {  # url sha256 destination
  [ -e "$3" ] && return 0
  curl -fL --retry 3 -o "$3.part" "$1"
  echo "$2  $3.part" | sha256sum -c --quiet -
  mv "$3.part" "$3"
}

mkdir -p "$KATAGO_DIR"
if [ -d "$REPO/.git" ]; then
  head=$(git -C "$REPO" rev-parse HEAD)
  if [ "$head" != "$COMMIT" ]; then
    echo "error: $REPO is at $head, expected $COMMIT" >&2
    exit 1
  fi
else
  git clone https://github.com/lightvector/KataGo.git "$REPO"
  git -C "$REPO" checkout --detach "$COMMIT"
fi

if [ ! -e "$CKPT.backup" ]; then    # the migration moves the original here, so this marks it done
  fetch "$CKPT_URL" "$CKPT_SHA" "$CKPT"
  "$PYTHON" "$REPO/python/migrate_defaultdict_to_dict.py" -checkpoint "$CKPT"
fi

if [ "${1:-}" = --engine ]; then
  mkdir -p "$ENGINE_DIR"
  if [ ! -e "$ENGINE_DIR/katago" ]; then
    fetch "$ENGINE_URL" "$ENGINE_SHA" "$ENGINE_DIR/engine.zip"
    "$PYTHON" -I -m zipfile -e "$ENGINE_DIR/engine.zip" "$ENGINE_DIR/engine"
    install -m 700 "$ENGINE_DIR/engine/katago" "$ENGINE_DIR/katago"
  fi
  fetch "$HUMAN_URL" "$HUMAN_SHA" "$ENGINE_DIR/b18c384nbt-humanv0.bin.gz"
  fetch "$MAIN_URL" "$MAIN_SHA" "$ENGINE_DIR/main-model.bin.gz"
fi
echo "ok: $REPO at $COMMIT, $CKPT"
