#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

resultados="${RESULTADOS:-aps2-resultados}"
nvcc_bin="${NVCC:-nvcc}"
cxx_bin="${CXX:-g++}"
mkdir -p "$resultados"

if [[ -f legado.cpp ]]; then
    legado=legado.cpp
else
    legado="$resultados/legado.cpp"
    git show 27f88c4:barenn.cpp > "$legado"
fi

{
    uname -a
    "$cxx_bin" --version
    "$nvcc_bin" --version
    if [[ -f commit.txt ]]; then
        cat commit.txt
    else
        git rev-parse HEAD
    fi
    sha256sum "$legado"
    "$cxx_bin" -std=c++17 -O3 -ffp-contract=off -g "$legado" -o barenn-legacy
    make -B CXX="$cxx_bin" NVCC="$nvcc_bin" barenn cuda
} 2>&1 | tee "$resultados/compilacao.txt"
