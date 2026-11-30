#!/bin/bash
#SBATCH --job-name=t1d_gendata
#SBATCH --partition=gpu1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=generate_%j.out
#SBATCH --error=generate_%j.err

set -euo pipefail

# Prevent BLAS/OpenMP threads from oversubscribing multiprocessing workers
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Write generated dataset directly to compute-node /tmp storage (never to Home)
export SIMULATION_RESULTS_DIR="${SIMULATION_RESULTS_DIR:-/tmp/cugp012/GeneratedDataset}"
mkdir -p "$SIMULATION_RESULTS_DIR"

echo "=========================================="
echo "T1D Population Dataset Generation Job"
echo "Job ID:        ${SLURM_JOB_ID:-local}"
echo "Hostname:      $(hostname)"
echo "Date:          $(date)"
echo "Submit Dir:    $(pwd)"
echo "Output Dir:    $SIMULATION_RESULTS_DIR"
echo "Slurm CPUs:    ${SLURM_CPUS_PER_TASK:-unset}"
echo "=========================================="
df -h /tmp || true

# Select Python environment: explicit PYTHON_BIN, cluster t1d env, or active python
if [ -n "${PYTHON_BIN:-}" ] && [ -x "${PYTHON_BIN}" ]; then
    :
elif [ -x "/nfs/slurm/cugp012/envs/t1d/bin/python" ]; then
    PYTHON_BIN="/nfs/slurm/cugp012/envs/t1d/bin/python"
elif command -v python &> /dev/null; then
    PYTHON_BIN="python"
else
    PYTHON_BIN="python3"
fi

echo "Using Python: $PYTHON_BIN ($($PYTHON_BIN --version))"

# Verify core dependencies and input virtual population pickle before starting
"$PYTHON_BIN" -c "import numpy, scipy, pandas; print('Dependencies OK: numpy=' + numpy.__version__ + ', pandas=' + pandas.__version__)"

if [ ! -f "all_subject_t1dexi_pilot_06222023.pkl" ]; then
    echo "ERROR: Input file 'all_subject_t1dexi_pilot_06222023.pkl' not found in $(pwd)" >&2
    exit 1
fi

"$PYTHON_BIN" -u datasetPop.py --dataset ALL --parallel --output-dir "$SIMULATION_RESULTS_DIR" "$@"

echo "=========================================="
echo "Generation Completed: $(date)"
echo "Generated .pkl files: $(find "$SIMULATION_RESULTS_DIR" -name '*.pkl' | wc -l)"
echo "Output disk usage:    $(du -sh "$SIMULATION_RESULTS_DIR" | cut -f1)"
echo "Dataset kept on compute node at: $SIMULATION_RESULTS_DIR"
echo "=========================================="
