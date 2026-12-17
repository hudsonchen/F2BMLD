#!/usr/bin/env bash
# Run from the F2BMLD repository root in the experiment environment.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
scripts=utils/cartpole_paper
out=${1:-results/cartpole_paper}
if [[ -e "$out" ]]; then
    echo "Output directory already exists. Pass a new output path for a full rerun." >&2
    exit 1
fi
sha256sum -c --quiet paper_data/inputs.sha256
python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else "Batched training requires CUDA.")'
mkdir -p "$out"
cp paper_data/inputs.sha256 "$out/"
for p in 0.0 0.1 0.2 0.3 0.4; do
    python "$scripts/prepare.py" --out "$out/prepared" --noise "$p"
done
python "$scripts/verify.py" --data "$out/prepared"
python "$scripts/train.py" --data "$out/prepared" --out "$out/primary" --lr 0.001 --sigma 1e-5 --zeta 1e-5 --lagrange 0.3
python "$scripts/evaluate.py" "$out"
