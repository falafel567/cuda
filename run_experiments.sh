#!/usr/bin/env bash
set -e
mkdir -p results
OUT="results/results.csv"
echo "variant,N,R,BS,outN,time_s,gflops,cgma,verify" > "$OUT"

echo "=== 1. Stabilizacja N_stab (BS=32, R=4 oraz R=36) ==="
for R in 4 36; do
  for N in 512 1024 1536 2048 3072 4096; do
    ./stencil "$N" "$R" 32 5 0 opt 1 >> "$OUT"
  done
done

echo "=== 2. Porownanie CPU vs GPU_OPT vs GPU_BAD (BS=16 i BS=32, N=2048, R=4 i R=24) ==="
for R in 4 24; do
  for BS in 16 32; do
    ./stencil 2048 "$R" "$BS" 5 1 all 1 >> "$OUT"
  done
done

echo "Gotowe! Wyniki zapisano do $OUT"
