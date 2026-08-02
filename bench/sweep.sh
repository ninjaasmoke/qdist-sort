#!/usr/bin/env bash
# Constant sweep. The tuning constants in detail/config.hpp are not guesses. They are
# whatever this script measured. k and B are coupled through the cache, since the
# classification buffers occupy (2k-1)*B*sizeof(T) bytes and must stay resident in L2 or
# the pass-count win is spent on buffer misses instead.
#
# Runs are pinned to one core. Migration invalidates L1 and L2 mid-measurement and shows
# up as a bimodal timing distribution, which is enough noise to bury the effect.
#
#   usage: bench/sweep.sh [n] [pattern]
set -euo pipefail
cd "$(dirname "$0")/.."
N="${1:-2000000}"
PAT="${2:-random}"
CXX="${CXX:-g++}"
mkdir -p build/sweep

printf '%-6s %-7s %-4s %-12s %s\n' "logk" "blockB" "U" "qdist" "speedup"
for LOGK in 6 7 8 9; do
  for BB in 256 512 1024; do
    for U in 6; do
      BIN="build/sweep/b_${LOGK}_${BB}_${U}"
      "$CXX" -std=c++20 -O3 -march=native -I. \
          -DQDIST_LOG_BUCKETS=$LOGK -DQDIST_BLOCK_BYTES=$BB -DQDIST_UNROLL=$U \
          -o "$BIN" bench/benchmark.cpp
      LINE=$(taskset -c 0 "$BIN" "$N" int "$PAT" | awk -v p="$PAT" '$1==p {print $3, $4}')
      printf '%-6s %-7s %-4s %-12s %s\n' "$LOGK" "$BB" "$U" ${LINE:-"fail fail"}
    done
  done
done
