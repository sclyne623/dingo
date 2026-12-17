#!/bin/bash -l
# Validate and time the GPU LISA response (branch claude/lisabeta-gpu-response).
# Read-only for the training run: loads its checkpoint, saves no model, and writes to a
# new directory. See lisa_gpu_response_validation.py.
#
# The branch is imported from its own worktree via PYTHONPATH; do NOT switch the shared
# checkout (/work/pi_mpuerrer_uri_edu/Sam/dingo). One-time setup, once the branch is on
# Unity:
#   git -C /work/pi_mpuerrer_uri_edu/Sam/dingo worktree add \
#       /work/pi_mpuerrer_uri_edu/Sam/dingo-gpu-response claude/lisabeta-gpu-response
#
# Usage:
#   sbatch lisa_gpu_response_validation.sh
#   TRAIN_DIR=/path/to/run sbatch lisa_gpu_response_validation.sh --workers-gpu-path 46,24

# GPU type, cores, memory and malloc settings as in train_12wk_free_time.sh. On gpu and
# gpu-preempt the node may differ from the uri-gpu training nodes; both paths are timed in
# the same job, so compare them with each other rather than with the training log.
#SBATCH -t 3:00:00
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=600G
#SBATCH -c 48
#SBATCH --constraint=avx512
#SBATCH -p uri-gpu,gpu,gpu-preempt
#SBATCH --open-mode=append
#SBATCH -o lisa_gpu_response.%j.out
#SBATCH -e lisa_gpu_response.%j.err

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
# A preempted job is requeued with the same job id and starts over in a new directory.
OUTDIR=$PROJECT/gpu_response_validation/$SLURM_JOB_ID
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
    OUTDIR=${OUTDIR}_restart$SLURM_RESTART_COUNT
fi
echo "host: $(hostname), partition: $SLURM_JOB_PARTITION, output: $OUTDIR"

for f in "$DINGO_WT/dingo/gw/transforms/lisa_gpu_transforms.py" "$CHECKPOINT" \
         "$TRAIN_DIR/local_settings.yaml"; do
    [ -f "$f" ] || { echo "Missing $f (see header)." >&2; exit 2; }
done
export PYTHONPATH="$DINGO_WT${PYTHONPATH:+:$PYTHONPATH}"
echo "dingo worktree: $DINGO_WT @ $(git -C "$DINGO_WT" log --oneline -1)"

mkdir -p "$PROJECT/gpu_response_validation"
cd "$PROJECT"
# The unit tests against lisabeta also run on the GPU here.
if python -c "import pytest" 2>/dev/null; then
    srun python -m pytest -q -p no:cacheprovider \
        "$DINGO_WT/tests/gw/transforms/test_lisa_gpu_transforms.py" || exit 1
else
    echo "pytest is not installed; skipping the unit tests."
fi
srun python "$DINGO_WT/misc_scripts/lisa_gpu_response_validation.py" \
    --checkpoint "$CHECKPOINT" \
    --local-settings "$TRAIN_DIR/local_settings.yaml" \
    --outdir "$OUTDIR" "$@"
