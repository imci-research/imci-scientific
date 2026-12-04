#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
out="${1:-assign-release-cuda}"
mkdir -p "$out"
git rev-parse HEAD > "$out/commit.txt"
python -VV > "$out/python.txt" 2>&1
python -m pip freeze > "$out/packages.txt"
nvidia-smi > "$out/nvidia-smi.txt"
python -c "from pathlib import Path; import subprocess,shutil; root=Path(subprocess.check_output(['rustc','--print','sysroot'],text=True).strip()); shutil.copyfile(root/'share/doc/rust/COPYRIGHT-library.html','RUST_STANDARD_LIBRARY_NOTICES.html')"
python -m pip install -e '.[cuda12,dev]'

IMCI_REQUIRE_CUDA=1 python -m pytest -q -rs --junitxml="$out/tests.xml" | tee "$out/tests.log"
python -c 'import sys, xml.etree.ElementTree as ET; suites=list(ET.parse(sys.argv[1]).iter("testsuite")); assert sum(int(s.get("tests",0)) for s in suites)>=503; assert all(int(s.get("skipped",0))==0 for s in suites)' "$out/tests.xml"

python benchmarks/stream_cuda.py --n 10000000 --k 4096 --dim 128 \
    --width 8 --batch-rows 250000 --tile-pairs 4194304 --backend gemm \
    --output "$out/cuda-stream-10m.json" | tee "$out/cuda-stream-10m.log"

python benchmarks/vector_reassignment.py --n 1000000 --k 4096 --dim 32 \
    --backend cuda_gemm --tile-pairs 4194304 --search secant --warm-rounds \
    --warm-duals --staged-rounds --rounds 4 --work-limit 12000000000 \
    --output "$out/cuda-vector-1m.json" | tee "$out/cuda-vector-1m.log"

python -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s["completed_rows"]==10000000 and s["summary"]["gemm"]["full_agreement"] and s["summary"]["gemm"]["gemm_tiles"]>0; r=json.load(open(sys.argv[2]))["results"][0]; assert r["status"]=="gap_target" and r["normalized_gap"]<=0.005' "$out/cuda-stream-10m.json" "$out/cuda-vector-1m.json"

python -m pip freeze > "$out/packages.txt"
tar -czf "${out%/}.tar.gz" -C "$(dirname "$out")" "$(basename "$out")"
