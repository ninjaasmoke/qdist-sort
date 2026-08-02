# qdist

An in-place k-way distribution sort whose splitters are empirical quantiles of an
oversampled random sample. Header-only, C++20, single-threaded.

On random `int` at n=10⁷ it runs 2.20x faster than `libstdc++ std::sort`. Across the
whole test matrix of five value types and eight input patterns, the slowest cell is
1.06x.

```cpp
#include "qdist_sort.hpp"

qdist::sort(v.begin(), v.end());                    // iterator pair
qdist::sort(v.begin(), v.end(), std::greater<>{});  // custom comparator
qdist::sort(records, std::less<>{}, &Record::key);  // range + projection
```

## 1. What it does differently

A quicksort resolves one bit of ordering information per pass, so it makes log₂(n) passes
over memory, about 23 of them at n=10⁷. Each pass is a full streaming traversal, and at
that size the array is much larger than L3, so the cost is bandwidth rather than
comparisons.

qdist resolves log₂(k) bits per pass by partitioning into k buckets at once. In the
shipped configuration that turns 23 levels into 3:

```mermaid
flowchart LR
    subgraph bin["binary quicksort: about 23 levels"]
        direction TB
        q0(["10⁷"]) --> q1(["5·10⁶"]) --> q2(["2.5·10⁶"]) --> q3(["···"]) --> q4(["≤ 48"])
    end
    subgraph qd["qdist at k=64: 3 levels"]
        direction TB
        d0(["10⁷"]) --> d1(["1.6·10⁵"]) --> d2(["2.4·10³"]) --> d3(["≤ 48"])
    end
```

Each arrow is one full streaming traversal of the data it covers, and 48 is the base case
where insertion sort takes over. The obstacle is that k-way partitioning only helps if the
buckets are actually balanced, since one bad splitter destroys the depth bound. That is an
order-statistics problem, and it has a known answer.

### The theorem being exploited

Draw a sample of size `s = αk` uniformly without replacement, sort it, and take every
α-th order statistic as a splitter. Each bucket's size is then a sum of indicator
variables, and Chernoff bounds it:

> With oversampling factor α = Θ(ε⁻² · log(n/δ)), every one of the k buckets holds at
> most (1+ε)·n/k elements with probability at least 1−δ.

Each level therefore shrinks the problem by a factor of k/(1+ε), which puts the recursion
depth at log_k(n) instead of log₂(n), with high probability rather than merely in
expectation. That bound is what the rest of the design is built on. The implementation
uses α = max(2, 0.2·log₂ n).

### What is not claimed

The comparison count is not reduced. Classifying one element against k buckets costs
log₂(k) comparisons, and there are log_k(n) levels:

```
log₂(k) · log_k(n)  =  log₂(k) · log₂(n)/log₂(k)  =  log₂(n)
```

That is identical to binary quicksort, as the information-theoretic lower bound requires.
The win lies in how those comparisons execute. There are about log₂(k) times fewer
streaming traversals of the array, the classifier is branchless where a Hoare partition
mispredicts on roughly half its comparisons at 15 to 20 cycles each, and elements
relocate in blocks through `memmove` and `memcpy` rather than one at a time.

Pass counts, measured with `make instrument`:

| n | element-visits / n | binary quicksort (log₂ n) | reduction |
|---|---|---|---|
| 10⁵ | 2.55 | 16.6 | 6.5x |
| 10⁶ | 3.57 | 19.9 | 5.6x |
| 10⁷ | 3.63 | 23.3 | 6.4x |

## 2. Results

n=10⁷ (n=10⁶ for `string` and `boxed`), `-O3 -march=native`, single thread pinned to one
core, best-of-9, GCC 16.1, 4-core x86-64 with 32 KiB L1d and 256 KiB L2 per core, 6 MiB
L3. Figures are speedup against `std::sort`, so higher is better.

| pattern | int | uint64 | double | string | boxed |
|---|---|---|---|---|---|
| random        | 2.20x | 2.04x | 1.97x | 1.74x | 1.06x |
| organ-pipe    | 2.30x | 2.92x | 2.61x | 2.15x | 2.24x |
| sawtooth      | 2.37x | 2.15x | 2.16x | 3.08x | 2.51x |
| few-uniques   | 4.12x | 3.49x | 3.85x | 5.60x | 4.17x |
| mostly-sorted | 5.40x | 7.17x | 8.20x | 7.20x | 4.24x |
| descending    | 8.43x | 6.23x | 6.06x | 8.72x | 3.46x |
| ascending     | 15.79x | 15.00x | 16.39x | 19.46x | 14.33x |
| all-equal     | 15.86x | 14.93x | 16.55x | 24.80x | 33.09x |

`boxed` is a 40-byte non-trivially-copyable struct. Its 1.06x is bound by move cost
rather than by classification, which is the same reason `string` trails the scalar types.

The large figures on the ordered patterns come from the presortedness guard (§3.4). The
ones on `few-uniques` and `all-equal` come additionally from equality buckets (§3.3),
which extract runs of equal keys in a single pass and never recurse into them.

## 3. Structure

```
qdist_sort.hpp            public API + task-queue driver
detail/config.hpp         tuning constants (all -D overridable)
detail/raw_array.hpp      aligned uninitialised storage
detail/sampler.hpp        quantile splitter selection, level planning
detail/classifier.hpp     Eytzinger splitter tree, interleaved descent
detail/block_permute.hpp  the in-place three-phase partition kernel
detail/base_case.hpp      insertion sort, heapsort, presortedness guard
tests/                    differential correctness + McIlroy adversary
bench/                    benchmark harness + constant sweep
```

The driver is an explicit stack of `(first, last, depth)` tasks rather than recursion.
Each task takes exactly one path through the following, and the only path that produces
new tasks is a partition:

```mermaid
flowchart TD
    pop["pop task (first, last, depth)"] --> small{"n ≤ 48?"}
    small -->|yes| ins["insertion sort"]
    small -->|no| bud{"depth == 0?"}
    bud -->|yes| heap["heap sort<br/>(worst-case fallback)"]
    bud -->|no| probe{"48 probes<br/>monotone?"}
    probe -->|"yes, §3.4"| guard["reverse and/or<br/>insertion pass"]
    probe -->|no| plan["plan k for this level<br/>sample αk elements<br/>take every α-th as a splitter"]
    plan --> ok{"usable<br/>splitters?"}
    ok -->|no| heap
    ok -->|yes| tree["build Eytzinger tree<br/>duplicate splitters ⇒ equality buckets"]
    tree --> part["three-phase in-place partition<br/>§3.1"]
    part --> whole{"did one bucket<br/>take everything?"}
    whole -->|yes| heap
    whole -->|no| push["push each bucket of size > 1<br/>at depth − 1<br/>equality buckets skipped"]
    push --> pop
    ins --> pop
    heap --> pop
    guard --> pop
```

### 3.1 The in-place block permutation

One level runs in three phases. Each row below is the array itself, with `│` separating
regions that are adjacent in memory.

```mermaid
flowchart TB
    p0["start<br/>unpartitioned range"]
    p0 --> p1
    p1["phase 1: classify, buffer, flush<br/>whole blocks of B, one bucket each, arbitrary order │ moved-from tail<br/>(plus k off-array buffers holding fewer than B elements each)"]
    p1 --> p2
    p2["phase 2: swap blocks until grouped by bucket<br/>bucket 0 blocks │ bucket 1 blocks │ ... │ bucket k−1 blocks │ moved-from tail"]
    p2 --> p3
    p3["phase 3: shift each run right, highest bucket first, then drain the buffers<br/>bucket 0 │ bucket 1 │ ... │ bucket k−1"]
```

Phase 1 classifies and buffers. Each element is appended to one of k buffers holding B
slots, and when a buffer fills, its B elements flush to a write cursor trailing the read
cursor. The in-place invariant is that a flush of B elements can only follow B reads, so
`write ≤ read` always holds and no unread element is overwritten. This is what removes
the O(n) scratch array that distribution sorts normally need.

Phase 2 groups the blocks. The flushed prefix holds whole single-bucket blocks in
arbitrary order, and an in-place swap permutation groups them by bucket. A block's owning
bucket is recovered by re-classifying its first element, so no per-block ownership table
is stored. Every swap places at least one block permanently, which bounds the phase at
`num_blocks` swaps with each element moved O(1) times.

Phase 3 expands. Each bucket's block run shifts right into its final region, highest
bucket first. Since `bucket_start[b] ≥ block_start[b]·B`, every run moves rightwards, so
descending order guarantees that sources are consumed before being overwritten. Residual
buffer contents are then appended.

Auxiliary space is O(k·B + log n): the classification buffers, a few k-sized counter
arrays, and the task stack.

### 3.2 Branchless classification

The k−1 splitters live in a perfect binary search tree in level-order (Eytzinger) layout.
Because k is a power of two the tree is perfect, so classification is exactly log₂(k)
iterations of

```cpp
i = 2*i + comp(tree[i], x);
```

with no bounds check and no branch. The compiler emits `cmp`, `setb`, `lea`, and the
misprediction term is zero by construction.

That descent is a chain of `Log` dependent L1 loads, since `tree[i]` cannot issue until
`i` is known. One element therefore costs roughly 7 × 5 = 35 cycles of pure latency with
the machine otherwise idle. Descents of distinct elements are mutually independent, so
`classify_batch` keeps U=6 of them in flight with the index array in registers and the
u-loop fully unrolled. Making that instruction-level parallelism explicit matters more
than it looks: leaving the reorder buffer to discover it across loop iterations costs
about 13% of total runtime on random `int` (1.75x becomes 1.52x).

### 3.3 Equality buckets

Duplicate splitters in the sample are direct evidence of heavy keys. When they appear,
the destination bucket becomes `2j + (x == splitter[j])`, so odd buckets hold runs of keys
equal to a splitter. Those buckets are already sorted, and recursion skips them entirely.
This produces the 15x to 33x figures on `all-equal`.

### 3.4 Presortedness guard

Before any distribution work, 48 evenly spaced probes test the range for monotonicity.
The probe is O(1), so it is safe to run at every level. If the probes are monotone
ascending, an insertion pass with a displacement budget of n runs. Insertion sort costs
Θ(n + Inv), so that budget admits exactly the class Inv ≤ n at a cost of about 2n.

The gate is what justifies so generous a budget. Getting 47 consecutive ascending probes
from a random permutation has probability 1/47!, so a false positive costs at most one
bailed pass and in practice never happens.

Descending ranges are verified and reversed. A descending prefix longer than n/2 is also
reversed and handed to the insertion pass rather than discarded.

### 3.5 Level planning

Taking the maximum k at every level is the obvious greedy choice and it is wrong. At
n=2·10⁶ with a base case of 32 it produces k = 128, 128, 2, 2: two full levels followed by
two 2-way splits whose pivot comes from a sample of two, which is a degenerate quicksort
carrying no balance guarantee.

Fixing the level count first and then spreading the bits evenly across it avoids this:

```
bits   = log₂(n / base_case)
levels = ceil(bits / log₂ kmax)     // minimum possible, so no pass is wasted
log_k  = ceil(bits / levels)        // spread evenly across those levels
```

The pass count matches greedy in the best case and beats it whenever greedy overshoots.
Every level now receives a sample large enough for the Chernoff bound to bite, and leaves
land in the base case by construction rather than by accident. Of everything described
here this is the largest single contributor: greedy level selection measures 1.59x on
random `int` where balanced selection measures 1.97x.

Note that k is a per-level decision, not a constant. With `kLogBuckets = 7` as the ceiling
and a base case of 48, the planner picks three levels of k=32 at n=10⁶ and three levels of
k=64 at n=10⁷. It reaches for the full k=128 only when the extra width would otherwise
force a fourth level.

### 3.6 Worst-case guarantee

Depth starts at `floor_log2(n) + 4` and decrements on every level, including degenerate
ones. Exhausting it falls back to heapsort, so the O(n log n) bound is unconditional.
`tests/adversarial.cpp` runs McIlroy's antiqsort adversary, which constructs a killer
input against qdist's own splitter choices, and checks that the result stays inside a
20·n·log₂n comparison envelope.

## 4. Tuning constants are measured, not reasoned

Every value in `detail/config.hpp` is the outcome of a sweep, and each is overridable at
the command line (`QDIST_LOG_BUCKETS`, `QDIST_BLOCK_BYTES`, `QDIST_UNROLL`,
`QDIST_BASE_CASE`, `QDIST_MIN_BLOCK`, `QDIST_OVERSAMPLE_NUM`), so any of it can be
re-derived on different hardware. `make sweep` runs the k×B grid.

| constant | value | evidence |
|---|---|---|
| `kBaseCaseSize` | 48 | 2.14x, against 1.97x at 32 and 1.79x at 16 |
| `kClassifyUnroll` | 6 | 2.16x; 4 leaves latency uncovered (1.92x), 12 and above spills (1.88x) |
| `kLogBuckets` | 7 (k ≤ 128) | plateau, see below |
| `kBlockBytes` | 512 | with the element floor below |
| `kMinBlockElements` | 64 | best across int, string and boxed simultaneously |

The k sweep is flat: 2.2x to 2.35x across k ∈ {64, 128, 256, 512}. That negative result
matters more than the positive ones. Doubling k halves the pass count and buys nothing
measurable, which means the kernel is no longer pass-bound and the remaining cost sits in
classification and element movement. k=128 is kept as the smallest k that reaches the
plateau, since it minimises buffer footprint. Any future work aimed at reducing passes is
therefore aimed at the wrong thing.

Block size answers to two independent constraints that a single byte budget conflates.
Only the tail cache line of each buffer is hot, because the rest is written once and read
once at flush, which is pure streaming. The resident working set is therefore
`kMaxDestBuckets × 64 B` = 16 KiB regardless of B, and the byte budget governs TLB reach
and flush granularity rather than L2 residency. Separately, a block is the unit of the
phase-2 permutation and costs one classifier descent to identify its owner, so below
roughly 64 elements that bookkeeping stops amortising. A pure byte budget violates the
second constraint for wide value types: at 512 B a 40-byte struct receives B=8 and
measures 0.93x. The element floor is what prevents that.

### Benchmark methodology

Two things have to hold before any of the numbers above mean anything.

Report best-of-N rather than median or mean. Interference from other cores, frequency
scaling and page faults can only add time, so the minimum is the consistent estimator of
the machine's actual throughput, whereas averaging mixes in a noise distribution with an
unbounded upper tail. MAD is still reported, purely as an unreliability flag.

Pin the run to one core. Migration invalidates L1 and L2 mid-measurement and shows up as
a bimodal timing distribution.

Without both, a sweep across the k×B grid returns 1.58x to 1.72x with no trend, which is
noise of the same magnitude as the effect being measured. With them, repeat runs agree to
within ±0.03x. The input copy is made outside the timed region and every configuration is
warmed up.

## 5. Building and testing

```sh
make test                                      # differential suite + adversary
make bench N=10000000                          # full matrix
make bench N=2000000 TYPE=int PATTERN=random   # one cell, seconds not minutes
make sweep                                     # k x B grid
make asan / make ubsan                         # sanitizers
make instrument                                # pass-count measurement
```

The differential suite runs 1841 checks with 0 failures, covering five value types
against eight patterns against 29 sizes (including 0, 1, 2, and every block and bucket
boundary) against both `std::less` and `std::greater`, plus the range and projection
overload. Output is checked for multiset equality against `std::stable_sort` rather than
merely for `is_sorted`.

The code is clean under `-fsanitize=address` and `-fsanitize=undefined`, reports 0
failures against the McIlroy adversary at n=10⁵ and n=10⁶, and compiles without warnings
at `-Wall -Wextra -Wpedantic`.

## 6. Requirements and limitations

Requires C++20 for `<bit>`, concepts and ranges, and random-access iterators. The value
type must be MoveConstructible, MoveAssignable and CopyConstructible, since splitters are
copied out of the sample.

The sort is not stable, so equal elements are not guaranteed to keep their relative order.
The comparator must be a strict weak ordering; passing one that is not, including `<` over
floats containing NaN, is undefined, exactly as it is for `std::sort`.

Execution is single-threaded. The driver is an explicit task queue rather than recursion,
so the structure is ready for parallel execution, but none is implemented.
