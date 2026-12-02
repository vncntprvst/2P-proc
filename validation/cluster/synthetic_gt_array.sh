#!/bin/bash
#SBATCH -t 03:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=96GB
#SBATCH --partition=ou_bcs_normal
#SBATCH --job-name=synthetic_gt
#SBATCH -o ./slurm_logs/synthetic_gt-%A_%a.ans

# Synthetic ground-truth z-correction benchmark (validation/synthetic_groundtruth_benchmark.py run),
# one synthetic recording per array task, in the validation pixi environment.
# Usage, from the repo root:
#   sbatch --array=1-N validation/cluster/synthetic_gt_array.sh <inputs dir> <output dir> <queue file>
# The inputs dir holds one ZSeries-* folder, the motion maps (*motion_maps.npz), noise_model.json
# and static_residual.npz. The queue file has one recording per line: <name> <extra run arguments>.

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
IN="$1"; OUT="$2"; QUEUE="$3"
read -r NAME ARGS < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$QUEUE")
ZSTACK=$(ls -d "$IN"/ZSeries-* | head -1)
MAPS=$(ls "$IN"/*motion_maps.npz | head -1)
# packages in ~/.local would shadow the environment's (e.g. an old narwhals breaks CaImAn's import)
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export LOKY_MAX_CPU_COUNT=$SLURM_CPUS_PER_TASK
mkdir -p "$OUT"
echo "Node $(hostname), task $SLURM_ARRAY_TASK_ID: $NAME $ARGS"
cd "$REPO/validation"
# --as-is: no environment update at job start (parallel tasks would race on it)
pixi run --as-is -q python -u synthetic_groundtruth_benchmark.py run --zstack "$ZSTACK" --maps "$MAPS" \
    --out "$OUT/$NAME" --noise-model "$IN/noise_model.json" \
    --static-residual "$IN/static_residual.npz" $ARGS
