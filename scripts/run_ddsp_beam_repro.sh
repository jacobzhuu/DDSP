#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_NAME="${1:-ddsp_b_beam_$(date +%Y%m%d_%H%M%S)}"
DATASETS_CSV="${2:-beauty}"
VICTIMS_CSV="${3:-SASRec}"
SEEDS_CSV="${4:-2020,2021,2022,2023,2024}"
RUN_DIR="${5:-$ROOT_DIR/runs/$RUN_NAME}"

IFS=',' read -r -a datasets <<< "$DATASETS_CSV"
IFS=',' read -r -a victims <<< "$VICTIMS_CSV"
IFS=',' read -r -a seeds <<< "$SEEDS_CSV"

mkdir -p "$RUN_DIR/configs" "$RUN_DIR/logs" "$RUN_DIR/results" "$RUN_DIR/cache" "$RUN_DIR/stdout"

MANIFEST_CSV="$RUN_DIR/results/run_manifest.csv"
RUN_LOG="$RUN_DIR/stdout/run.log"

echo "dataset,victim,generator,seed,config_path,log_path,status" > "$MANIFEST_CSV"

template_conf() {
  local ds="$1"
  case "$ds" in
    beauty) echo "conf/ddsp_beauty.conf" ;;
    sports) echo "conf/ddsp_sports.conf" ;;
    toys) echo "conf/ddsp_toys.conf" ;;
    *) echo "Unknown dataset alias: $ds" >&2; return 1 ;;
  esac
}

echo "[$(date '+%F %T')] RUN_DIR=$RUN_DIR" | tee -a "$RUN_LOG"
echo "[$(date '+%F %T')] DATASETS=$DATASETS_CSV VICTIMS=$VICTIMS_CSV SEEDS=$SEEDS_CSV GENERATOR=beam" | tee -a "$RUN_LOG"

for ds in "${datasets[@]}"; do
  base_conf="$(template_conf "$ds")"
  for victim in "${victims[@]}"; do
    for seed in "${seeds[@]}"; do
      run_id="${ds}_${victim}_beam_seed${seed}"
      cfg="$RUN_DIR/configs/${run_id}.conf"
      log_file="$RUN_DIR/logs/${run_id}.log"
      cache_dir="$RUN_DIR/cache/${ds}_${victim}_seed${seed}"
      output_dir="$RUN_DIR/model_output/${run_id}"

      cp "$base_conf" "$cfg"
      sed -i "s/^seed=.*/seed=${seed}/" "$cfg"
      sed -i "s/^rec.model.name=.*/rec.model.name=${victim}/" "$cfg"
      sed -i "s/^sequence.generator=.*/sequence.generator=beam/" "$cfg"
      sed -i "s|^rec_model_save_dir=.*|rec_model_save_dir=${cache_dir}|" "$cfg"
      sed -i "s|^output.setup=.*|output.setup=on -dir ${output_dir}|" "$cfg"

      if [[ -s "$log_file" ]] && grep -q "__RUN_FINISHED__" "$log_file"; then
        echo "[$(date '+%F %T')] SKIP  ${run_id} (existing completed log)" | tee -a "$RUN_LOG"
        echo "${ds},${victim},beam,${seed},${cfg},${log_file},skipped" >> "$MANIFEST_CSV"
        continue
      fi

      echo "[$(date '+%F %T')] START ${run_id}" | tee -a "$RUN_LOG"

      python SELFRec.py -c "$cfg" 2>&1 | tee "$log_file"
      echo "__RUN_FINISHED__" >> "$log_file"

      echo "[$(date '+%F %T')] END   ${run_id}" | tee -a "$RUN_LOG"
      echo "${ds},${victim},beam,${seed},${cfg},${log_file},finished" >> "$MANIFEST_CSV"
    done
  done
done

python scripts/summarize_paper_repro.py --run-dir "$RUN_DIR"

echo "[$(date '+%F %T')] DONE. Results saved to $RUN_DIR/results" | tee -a "$RUN_LOG"
