#!/bin/bash
#SBATCH --job-name=t1d_gendata
#SBATCH --partition=main
#SBATCH --nodelist=gpu1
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
MIN_REQUIRED_TOTAL_GB="${MIN_REQUIRED_TOTAL_GB:-16.0}"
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

# Preflight: verify dependencies, writability, and /tmp free space via os.statvfs() (df is restricted)
"$PYTHON_BIN" - "$SIMULATION_RESULTS_DIR" "$MIN_REQUIRED_TOTAL_GB" << 'EOF'
import os
import sys
from pathlib import Path

import numpy
import scipy
import pandas

print(f"Dependencies OK: numpy={numpy.__version__}, scipy={scipy.__version__}, pandas={pandas.__version__}")

out_dir = Path(sys.argv[1])
min_total_gb = float(sys.argv[2])

if not os.access(out_dir, os.W_OK):
    print(f"ERROR: Output directory is not writable: {out_dir}", file=sys.stderr)
    sys.exit(1)

existing_bytes = sum(p.stat().st_size for p in out_dir.rglob("*.pkl"))
existing_gb = existing_bytes / (1024 ** 3)

st = os.statvfs(out_dir)
total_gb = (st.f_blocks * st.f_frsize) / (1024 ** 3)
avail_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3)
needed_additional_gb = max(2.0, min_total_gb - existing_gb)

print(f"Storage on {out_dir}: total={total_gb:.2f} GiB | available={avail_gb:.2f} GiB | existing_pkl={existing_gb:.2f} GiB")
if avail_gb < needed_additional_gb:
    print(
        f"ERROR: Insufficient free space on {out_dir} "
        f"(available={avail_gb:.2f} GiB < required={needed_additional_gb:.2f} GiB).",
        file=sys.stderr,
    )
    sys.exit(1)
EOF

if [ ! -f "all_subject_t1dexi_pilot_06222023.pkl" ]; then
    echo "ERROR: Input file 'all_subject_t1dexi_pilot_06222023.pkl' not found in $(pwd)" >&2
    exit 1
fi

"$PYTHON_BIN" -u datasetPop.py --dataset ALL --parallel --output-dir "$SIMULATION_RESULTS_DIR" "$@"

# Final inventory via Python (avoids restricted df/du commands)
"$PYTHON_BIN" - "$SIMULATION_RESULTS_DIR" << 'EOF'
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
pkls = list(out_dir.rglob("*.pkl"))
total_gb = sum(p.stat().st_size for p in pkls) / (1024 ** 3)
print("==========================================")
print(f"Generated .pkl files: {len(pkls)}")
print(f"Output disk usage:    {total_gb:.3f} GiB")
print(f"Dataset kept on compute node at: {out_dir}")
print("==========================================")
EOF
