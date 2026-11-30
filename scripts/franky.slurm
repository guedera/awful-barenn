#!/usr/bin/env bash
#SBATCH --job-name=aps2-barenn
#SBATCH --partition=sunny_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=aps2-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

resultados="${RESULTADOS:-aps2-resultados}"
mkdir -p "$resultados"
for programa in barenn-legacy barenn barenn-cuda-inicial barenn-cuda; do
    if [[ ! -x "$programa" ]]; then
        printf 'Compile no head-node com bash scripts/franky-build.sh antes do sbatch. Falta %s.\n' "$programa" >&2
        exit 1
    fi
done

{
    uname -a
    lscpu
    nvidia-smi
    sha256sum optdigits.tra optdigits.tes optdigits.tra2
} > "$resultados/ambiente.txt"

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
