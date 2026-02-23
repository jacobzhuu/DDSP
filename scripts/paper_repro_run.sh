#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="runs/paper_repro/${RUN_ID}"
CFG_DIR="${RUN_DIR}/configs"
LOG_DIR="${RUN_DIR}/logs"
RESULT_DIR="${RUN_DIR}/results"
CACHE_DIR="${RUN_DIR}/cache"

mkdir -p "$CFG_DIR" "$LOG_DIR" "$RESULT_DIR" "$CACHE_DIR"

MANIFEST="${RESULT_DIR}/run_manifest.csv"
echo "run_id,dataset,victim,generator,seed,config_path,log_path" > "$MANIFEST"

datasets=("beauty" "sports" "toys")
victims=("SASRec" "CL4SRec")
generators=("greedy" "beam")
seeds=(2020 2021 2022 2023 2024)

base_config_for_dataset() {
  case "$1" in
    beauty) echo "conf/ddsp_beauty.conf" ;;
    sports) echo "conf/ddsp_sports.conf" ;;
    toys) echo "conf/ddsp_toys.conf" ;;
    *)
      echo "Unknown dataset alias: $1" >&2
      exit 1
      ;;
  esac
}

for ds in "${datasets[@]}"; do
  base_cfg="$(base_config_for_dataset "$ds")"
  for victim in "${victims[@]}"; do
    for generator in "${generators[@]}"; do
      for seed in "${seeds[@]}"; do
        run_name="${ds}_${victim}_${generator}_seed${seed}"
        cfg_path="${CFG_DIR}/${run_name}.conf"
        log_path="${LOG_DIR}/${run_name}.log"
        cache_path="${CACHE_DIR}/${ds}_${victim}_seed${seed}"
        model_out_dir="${RUN_DIR}/model_output/${run_name}"

        cp "$base_cfg" "$cfg_path"
        {
          echo ""
          echo "# Auto-overrides for paper reproduction"
          echo "seed=${seed}"
          echo "rec.model.name=${victim}"
          echo "sequence.generator=${generator}"
          echo "rec_model_save_dir=${cache_path}"
          echo "output.setup=off -dir ${model_out_dir}"
          echo "poison.set="
          echo "surrogate.checkpoint="
        } >> "$cfg_path"

        echo "======================================================================"
        echo "[RUN] ${run_name}"
        echo "Config: ${cfg_path}"
        echo "Log:    ${log_path}"
        echo "======================================================================"

        python SELFRec.py -c "$cfg_path" 2>&1 | tee "$log_path"

        echo "${RUN_ID},${ds},${victim},${generator},${seed},${cfg_path},${log_path}" >> "$MANIFEST"
      done
    done
  done
done

python scripts/summarize_paper_repro.py --run-dir "$RUN_DIR"

echo ""
echo "All runs finished."
echo "Run directory: ${RUN_DIR}"
echo "Manifest:      ${MANIFEST}"
echo "Per-run CSV:   ${RESULT_DIR}/per_run_metrics.csv"
echo "Mean/Std CSV:  ${RESULT_DIR}/mean_std_metrics.csv"
echo "Summary TXT:   ${RESULT_DIR}/summary.txt"
