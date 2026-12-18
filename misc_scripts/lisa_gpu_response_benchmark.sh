#!/bin/bash -l
# Benchmark ProjectLISAModes variants on real batches, then validate the fastest eager and
# fastest compiled variant against the CPU path, with in-training timing at 24 workers.
# Read-only for the training run; writes to a new directory. See
# lisa_gpu_response_benchmark.py and lisa_gpu_response_validation.py.
#
# Uses the worktree /work/pi_mpuerrer_uri_edu/Sam/dingo-gpu-response (branch
# claude/lisabeta-gpu-response); do NOT switch the shared checkout.
#
# Usage:
#   sbatch lisa_gpu_response_benchmark.sh
#   REFERENCE_COMMIT=8c8414b WORKERS=24 sbatch lisa_gpu_response_benchmark.sh

#SBATCH -t 2:00:00
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=600G
#SBATCH -c 48
#SBATCH --constraint=avx512
#SBATCH -p uri-gpu,gpu,gpu-preempt
#SBATCH --open-mode=append
#SBATCH -o lisa_gpu_benchmark.%j.out
#SBATCH -e lisa_gpu_benchmark.%j.err

export TMP=/dev/shm
export TMPDIR=/dev/shm
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export GLIBC_TUNABLES=glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=68719476736

module load uri/main GSL/2.7-GCC-11.3.0 GCC/11.3.0 FFTW/3.3.10-GCC-11.3.0 Python/3.10.4-GCCcore-11.3.0-bare
source /work/pi_mpuerrer_uri_edu/Sam/lisabeta_env/bin/activate

PROJECT=/work/pi_mpuerrer_uri_edu/projects/LISA_npe
DINGO_WT=${DINGO_WT:-/work/pi_mpuerrer_uri_edu/Sam/dingo-gpu-response}
TRAIN_DIR=${TRAIN_DIR:-$PROJECT/12wk_free_time}
CHECKPOINT=${CHECKPOINT:-$TRAIN_DIR/model_latest.pt}
# The implementation before the batched-modes rewrite, for accuracy and speed comparison.
REFERENCE_COMMIT=${REFERENCE_COMMIT:-8c8414b}
WORKERS=${WORKERS:-24}
OUTDIR=$PROJECT/gpu_response_benchmark/$SLURM_JOB_ID
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
    OUTDIR=${OUTDIR}_restart$SLURM_RESTART_COUNT
fi
echo "host: $(hostname), partition: $SLURM_JOB_PARTITION, output: $OUTDIR"

for f in "$DINGO_WT/dingo/gw/transforms/lisa_gpu_transforms.py" "$CHECKPOINT" \
         "$TRAIN_DIR/local_settings.yaml"; do
    [ -f "$f" ] || { echo "Missing $f." >&2; exit 2; }
done
export PYTHONPATH="$DINGO_WT${PYTHONPATH:+:$PYTHONPATH}"
# Inductor's caches go to node-local memory, not $HOME.
export TORCHINDUCTOR_CACHE_DIR=/dev/shm/inductor_$SLURM_JOB_ID
export TRITON_CACHE_DIR=/dev/shm/triton_$SLURM_JOB_ID
echo "dingo worktree: $DINGO_WT @ $(git -C "$DINGO_WT" log --oneline -1)"

mkdir -p "$PROJECT/gpu_response_benchmark"
cd "$PROJECT"
if python -c "import pytest" 2>/dev/null; then
    srun python -m pytest -q -p no:cacheprovider \
        "$DINGO_WT/tests/gw/transforms/test_lisa_gpu_transforms.py" || exit 1
fi

REFERENCE=/dev/shm/reference_lisa_gpu_transforms_$SLURM_JOB_ID.py
git -C "$DINGO_WT" show "$REFERENCE_COMMIT:dingo/gw/transforms/lisa_gpu_transforms.py" \
    > "$REFERENCE" || exit 2
srun python "$DINGO_WT/misc_scripts/lisa_gpu_response_benchmark.py" \
    --checkpoint "$CHECKPOINT" \
    --local-settings "$TRAIN_DIR/local_settings.yaml" \
    --outdir "$OUTDIR/benchmark" \
    --reference-module "$REFERENCE" || exit 1

# Fastest eager and fastest compiled variant whose accuracy against the reference is fine.
read -r EAGER COMPILED < <(python - "$OUTDIR/benchmark/benchmark.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))["variants"]
def best(kind):
    ok = [
        (v["s_per_batch"], k) for k, v in r.items()
        if k.startswith(kind + ":") and "s_per_batch" in v
        and all(a["max_mismatch"] < 1e-12 for a in v["accuracy"].values())
    ]
    return min(ok)[1].split(":")[1] if ok else "none"
print(best("eager"), best("compile"))
EOF
)
echo "Validating eager chunk $EAGER and compiled chunk $COMPILED with $WORKERS workers."
for run in "eager:$EAGER" "compile:$COMPILED"; do
    kind=${run%%:*}; chunk=${run##*:}
    [ "$chunk" = none ] && { echo "No usable $kind variant."; continue; }
    extra=(); [ "$kind" = compile ] && extra=(--compile)
    srun python "$DINGO_WT/misc_scripts/lisa_gpu_response_validation.py" \
        --checkpoint "$CHECKPOINT" \
        --local-settings "$TRAIN_DIR/local_settings.yaml" \
        --outdir "$OUTDIR/validation_${kind}_$chunk" \
        --workers-cpu-path '' --workers-gpu-path "$WORKERS" \
        --chunk-size "$chunk" "${extra[@]}"
done
