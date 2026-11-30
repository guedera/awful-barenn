#!/usr/bin/env python3
"""Compara as quatro versões no mesmo nó e salva as saídas brutas."""

import csv
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNS = int(os.environ.get("BARENN_RUNS", "5"))
VERSIONS = ("barenn-legacy", "barenn", "barenn-cuda-inicial", "barenn-cuda")
METRICS = (
    "Tempo de treino",
    "Inferencia CPU (s)",
    "Inferencia CUDA (s)",
    "H2D CUDA (s)",
    "D2H CUDA (s)",
)


def run(binary, train, test, prefix, threads="4", trace=False):
    env = dict(os.environ, BARENN_PROFILE="1", BARENN_THREADS=threads)
    if trace:
        env["BARENN_VALIDACAO"] = str(Path(f"{prefix}.csv"))
    result = subprocess.run(
        [str(ROOT / binary), str(train), str(test)], cwd=ROOT, env=env,
        capture_output=True, text=True,
    )
    Path(f"{prefix}.out").write_text(result.stdout)
    Path(f"{prefix}.err").write_text(result.stderr)
    result.check_returncode()
    return result.stdout, result.stderr


def without_time(stdout):
    return "\n".join(line for line in stdout.splitlines()
                     if not line.startswith("Tempo de treino"))


def compare_trace(expected, observed):
    with expected.open() as left_file, observed.open() as right_file:
        a = list(csv.reader(left_file))
        b = list(csv.reader(right_file))
    if not a or len(a) != len(b):
        raise ValueError(f"Tamanho divergente em {observed}")
    max_error = 0.0
    for index, (left, right) in enumerate(zip(a, b), start=1):
        if len(left) != len(right) or left[:2] != right[:2] or (left[0] == "imagem" and left[2] != right[2]):
            raise ValueError(f"Registro divergente em {observed}:{index}")
        for x, y in zip(map(float, left[2:]), map(float, right[2:])):
            if not math.isclose(x, y, abs_tol=1e-6, rel_tol=1e-5):
                raise ValueError(f"Valor divergente em {observed}:{index}: {x} / {y}")
            max_error = max(max_error, abs(x - y))
    return max_error


def main():
    if RUNS < 1:
        raise ValueError("BARENN_RUNS deve ser positivo")
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "aps2-resultados").resolve()
    out.mkdir(parents=True, exist_ok=True)
    test = ROOT / "optdigits.tes"
    for train in ("optdigits.tra", "optdigits.tra2"):
        prefixes = {binary: out / f"corretude-{train}-{binary}" for binary in VERSIONS}
        baseline = None
        for binary in VERSIONS:
            prefix = prefixes[binary]
            stdout, _ = run(binary, train, test, prefix, trace=binary != VERSIONS[0])
            summary = without_time(stdout)
            if baseline is None:
                baseline = summary
            elif summary != baseline:
                raise ValueError(f"Resumo divergente: {train}, {binary}. Confira {prefix}.out")
            if binary in VERSIONS[2:]:
                error = compare_trace(Path(f'{prefixes["barenn"]}.csv'),
                                      Path(f"{prefix}.csv"))
                print(f"Corretude {train} / {binary}: erro absoluto máximo = {error:g}", flush=True)

    configurations = [(name, "4") for name in VERSIONS] + [("barenn", "1"), ("barenn", "2")]
    collected = {item: {metric: [] for metric in METRICS} for item in configurations}
    for repetition in range(1, RUNS + 1):
        for name, threads in configurations:
            prefix = out / f"{name}-{threads}t-run{repetition}"
            stdout, stderr = run(name, "optdigits.tra", test, prefix, threads)
            for metric in METRICS:
                match = re.search(rf"^{re.escape(metric)} ([0-9.eE+-]+)", stdout + stderr, re.M)
                if match:
                    collected[(name, threads)][metric].append(float(match.group(1)))

    print("| Binário | Threads CPU | Métrica | Valores (s) | Mediana (s) |")
    print("| --- | ---: | --- | --- | ---: |")
    for (name, threads), metrics in collected.items():
        for metric, values in metrics.items():
            if values:
                raw = " / ".join(f"{value:.7g}" for value in values)
                print(f"| {name} | {threads} | {metric} | {raw} | {statistics.median(values):.7g} |")


if __name__ == "__main__":
    main()
