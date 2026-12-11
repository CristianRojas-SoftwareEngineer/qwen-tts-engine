#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Mide el rendimiento del motor en la máquina actual (pensado para CircleCI), sin carga y con la
# carga sintética de referencia: --caps, --self-test, puerta de determinismo y el corpus de
# evaluación completo (ci-common.sh) en rondas alternadas, con el RTF de la línea «Audio:» del log
# (tiempo de síntesis entre la duración del audio entregado). Termina con la mediana por texto y
# condición y el veredicto de tiempo real de esta máquina: mediana menor que 1 en todo el corpus.
# Uso: scripts/ci-measure-rtf.sh <hilos> <carpeta de salida>
#   BIN = ruta del binario; ROUNDS = rondas por condición (3 por defecto).
# La carga es scripts/SyntheticLoad.ps1 con un hilo copiando 256 MiB en bucle; necesita PowerShell
# (pwsh o, en Windows, powershell.exe).
set -euo pipefail
source "$(dirname "$0")/ci-common.sh"

THREADS="${1:-4}"
OUT="${2:-measurement}"
BIN="${BIN:-target/release/qwen_tts}"
ROUNDS="${ROUNDS:-3}"
LOAD_SCRIPT="$(dirname "$0")/SyntheticLoad.ps1"
PS="$(command -v pwsh || command -v powershell.exe || command -v powershell || true)"
[ -n "$PS" ] || { echo "Falta PowerShell (pwsh) para la carga sintética" >&2; exit 1; }
mkdir -p "$OUT"

load() { "$PS" -NoProfile -ExecutionPolicy Bypass -File "$LOAD_SCRIPT" -Action "$1" -Tag ci "${@:2}"; }
trap 'load Stop > /dev/null 2>&1 || true' EXIT

echo "== Máquina"
uname -a
if [ -r /sys/fs/cgroup/cpu.max ]; then echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max)"; fi
echo "hilos del motor: $THREADS"

echo "== --caps"
"$BIN" --caps
echo "== --self-test"
"$BIN" --self-test > "$OUT/self-test.log" 2>&1 || { tail -20 "$OUT/self-test.log"; exit 1; }
tail -1 "$OUT/self-test.log"
echo "== Carga sintética"
load SelfTest

# Puerta de determinismo: dos generaciones por texto con el mismo hash. Ese hash es la referencia
# de esta máquina (otra CPU, otro BLAS u otro -j dan otro PCM, igual de determinista) y toda
# corrida medida tiene que reproducirlo.
echo "== Puerta de determinismo"
print_table_header
for key in $CORPUS_IDS; do
    for g in 1 2; do measure_one "$BIN" "$THREADS" "$key" "$g" puerta "$OUT"; done
    h1=$(pcm_hash "$OUT/puerta_${key}_1.wav")
    h2=$(pcm_hash "$OUT/puerta_${key}_2.wav")
    [ "$h1" = "$h2" ] || { echo "Puerta de determinismo fallida en $key: $h1 frente a $h2" >&2; exit 1; }
    eval "GATE_${key//-/_}=$h1"
done

# Rondas alternadas (sin carga, con carga; después al revés) para que la deriva de la máquina no
# favorezca a ninguna condición.
echo "== Síntesis ($ROUNDS rondas por condición)"
print_table_header | tee "$OUT/rows.txt"
for rep in $(seq 1 "$ROUNDS"); do
    if [ $((rep % 2)) -eq 1 ]; then order="sin-carga con-carga"; else order="con-carga sin-carga"; fi
    for cond in $order; do
        if [ "$cond" = con-carga ]; then load Start -Threads 1 -ChunkMB 256 > /dev/null; fi
        for key in $CORPUS_IDS; do
            measure_one "$BIN" "$THREADS" "$key" "$rep" "$cond" "$OUT" | tee -a "$OUT/rows.txt"
            gate_var="GATE_${key//-/_}"
            h=$(pcm_hash "$OUT/${cond}_${key}_${rep}.wav")
            [ "$h" = "${!gate_var}" ] || { echo "Hash distinto en $cond $key $rep: $h (puerta ${!gate_var})" >&2; exit 1; }
        done
        if [ "$cond" = con-carga ]; then load Stop > /dev/null; fi
    done
done

echo "== Resumen: mediana de RTF por texto y condición"
awk 'NR > 1 { v[$1 FS $2] = v[$1 FS $2] " " $4 }
     END {
       for (k in v) {
         n = split(substr(v[k], 2), a, " ")
         for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) if (a[j] < a[i]) { t = a[i]; a[i] = a[j]; a[j] = t }
         m = (n % 2) ? a[(n + 1) / 2] : (a[n / 2] + a[n / 2 + 1]) / 2
         split(k, f, FS); printf "%-10s %-13s %.3f\n", f[1], f[2], m
         if (m >= 1) fail[f[1]] = 1; seen[f[1]] = 1
       }
       for (c in seen) printf "veredicto %s: %s\n", c, (c in fail) ? "sin tiempo real" : "tiempo real"
     }' "$OUT/rows.txt" | sort | tee "$OUT/resumen.txt"
