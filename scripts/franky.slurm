#!/usr/bin/env bash
#SBATCH --job-name=aps2-barenn
#SBATCH --partition=sunny_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=aps2-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

resultados="${RESULTADOS:-aps2-resultados}"
mkdir -p "$resultados"
nvcc_bin="${NVCC:-nvcc}"
cxx_bin="${CXX:-c++}"
if ! command -v "$nvcc_bin" >/dev/null; then
    printf '%s\n' 'Carregue o módulo CUDA no Franky antes de enviar o job.' >&2
    exit 1
fi

{
    uname -a
    lscpu
    nvidia-smi
    "$cxx_bin" --version
    "$nvcc_bin" --version
    git rev-parse HEAD
    sha256sum optdigits.tra optdigits.tes optdigits.tra2
} > "$resultados/ambiente.txt"

git show 27f88c4:barenn.cpp > "$resultados/legado.cpp"
"$cxx_bin" -std=c++17 -O3 -ffp-contract=off -g "$resultados/legado.cpp" -o barenn-legacy
make -B CXX="$cxx_bin" NVCC="$nvcc_bin" barenn cuda
python3 scripts/benchmark.py "$resultados" | tee "$resultados/benchmark.md"

if command -v perf >/dev/null; then
    for programa in barenn-legacy barenn; do
        perf stat -r 5 -e task-clock,cycles,instructions,cache-references,cache-misses \
            -o "$resultados/perf-$programa.txt" "./$programa" >/dev/null ||
            printf 'perf indisponível para %s neste nó\n' "$programa"
    done
fi
if command -v nsys >/dev/null; then
    for programa in barenn-cuda-inicial barenn-cuda; do
        nsys profile --trace=cuda --stats=true --force-overwrite=true \
            -o "$resultados/nsys-$programa" "./$programa" \
            > "$resultados/nsys-$programa.txt" 2>&1 ||
            printf 'Nsight Systems falhou para %s; veja o log.\n' "$programa"
    done
fi
if command -v ncu >/dev/null; then
    for programa in barenn-cuda-inicial barenn-cuda; do
        ncu --section Occupancy --section SpeedOfLight --section MemoryWorkloadAnalysis \
            --launch-skip 0 --launch-count 1 --kernel-name regex:treinar_epoca \
            --force-overwrite -o "$resultados/ncu-$programa" "./$programa" \
            > "$resultados/ncu-$programa.txt" 2>&1 ||
            printf 'Nsight Compute falhou para %s; veja o log.\n' "$programa"
    done
fi
