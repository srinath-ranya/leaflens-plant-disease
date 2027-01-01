#!/usr/bin/env bash
# Duplicate-leakage study (local or Kaggle).
# Builds 4 manifests per PlantVillage version: as is / exact duplicates removed / near-duplicates removed /
# all images kept but near-duplicate groups split together ("group"),
# checks leakage in each, then trains every model on every condition.
#
# Usage:  bash scripts/run_leakage_grid.sh pv15          # 15-class version
#         bash scripts/run_leakage_grid.sh pv38          # 38-class version (colour images only!)
#         SEEDS="0 1 2" EPOCHS=10 bash scripts/run_leakage_grid.sh pv15
# Models per version have defaults; override with MODELS="resnet50 vit_small_patch16_224".
set -euo pipefail
cd "$(dirname "$0")/.."

DS=${1:?give pv15 or pv38}
SEEDS=${SEEDS:-0}
EPOCHS=${EPOCHS:-10}
NEAR=${NEAR:-2}                                 # pHash distance that counts as a near-duplicate (chosen by eye)
TRAIN_MODES=${TRAIN_MODES:-"none near group"}   # conditions trained for every model
EXACT_FOR=${EXACT_FOR-"pv15:resnet34"}          # set EXACT_FOR="" to disable (no colon: empty must not mean default). 'exact' only here: removing exact copies made no difference in a pilot (p=0.33)
DATA_DIR=${DATA_DIR:-data}                      # point DATA_DIR / RUNS_DIR at a drive with space
RUNS_DIR=${RUNS_DIR:-runs}
SOURCES=${SOURCES:-configs/datasets.yaml}       # local runs: configs/datasets.yaml (edit its paths first)
BUILD_MODES=${BUILD_MODES:-"none exact near group"}   # e.g. "none near group" when no model here trains on 'exact'
WORKERS=${WORKERS:-4}
if [ "$DS" = "pv15" ]; then MODELS=${MODELS:-"resnet34 vit_small_patch16_224"}; else MODELS=${MODELS:-"resnet50 vit_small_patch16_224"}; fi

for MODE in $BUILD_MODES; do
  OUT=$DATA_DIR/${DS}_${MODE}
  if [ ! -f "$OUT/manifest.csv" ]; then
    # leafgroup = split and groups from splits/<ds>_leafgroup.csv (pHash + DINOv2 same-leaf groups)
    # (Kaggle jobs ship splits/<ds>_leafgroup_valtest.csv instead: only val/test rows, the rest = train; same split, smaller job)
    if [ "$MODE" = "leafgroup" ]; then
      DEDUPE=group
      if [ -f "splits/${DS}_leafgroup.csv" ]; then EXTRA="--split-file splits/${DS}_leafgroup.csv"
      else EXTRA="--split-file splits/${DS}_leafgroup_valtest.csv --split-default train"; fi
    else DEDUPE=$MODE; EXTRA=""; fi
    python scripts/build_dataset.py --sources "$SOURCES" --only "$DS" --raw-labels --dedupe "$DEDUPE" --max-dist "$NEAR" \
      --val 0.1 --test 0.2 --min-per-class 1 --out "$OUT" --resize 256 --workers "$WORKERS" $EXTRA
    python scripts/leakage_check.py --manifest "$OUT/manifest.csv"
  fi
done

for SEED in $SEEDS; do
  for MODEL in $MODELS; do
    MODES_HERE="$TRAIN_MODES"
    for X in $EXACT_FOR; do [ "$X" = "$DS:$MODEL" ] && MODES_HERE="none exact near group"; done
    for MODE in $MODES_HERE; do
      NAME=${DS}_${MODE}_${MODEL%%_*}${TAG:-}_s${SEED}   # TAG e.g. "-lr1e-4" for a variant run (keeps names distinct)
      if ls "$RUNS_DIR"/*_"$NAME"/metrics.json >/dev/null 2>&1; then echo "skip $NAME (done)"; continue; fi
      python scripts/train.py --manifest "$DATA_DIR/${DS}_${MODE}/manifest.csv" --runs "$RUNS_DIR" --arch "$MODEL" \
        --epochs "$EPOCHS" --seed "$SEED" --workers "$WORKERS" --no-balanced --aug light --name "$NAME" ${TRAIN_ARGS:-}
    done
  done
done
echo "Grid done. Compare in the dashboard (Experiments page) or: python scripts/summarise_runs.py"
