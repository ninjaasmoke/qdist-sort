CXX      ?= g++
CXXFLAGS ?= -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -I.
DBGFLAGS  = -std=c++20 -O1 -g -march=native -Wall -Wextra -Wpedantic -I. -DQDIST_DEBUG

# Benchmark parameters. Runs are pinned to one core, since migration invalidates L1 and
# L2 mid-measurement and shows up as a bimodal timing distribution.
N       ?= 10000000
TYPE    ?= all
PATTERN ?= all
PIN     ?= taskset -c 0

.PHONY: all test bench sweep asan ubsan instrument clean

all: test bench

build:
	@mkdir -p build

test: build
	$(CXX) $(CXXFLAGS) -o build/correctness tests/correctness.cpp
	$(CXX) $(CXXFLAGS) -o build/adversarial tests/adversarial.cpp
	./build/correctness
	./build/adversarial

bench: build
	$(CXX) $(CXXFLAGS) -o build/benchmark bench/benchmark.cpp
	$(PIN) ./build/benchmark $(N) $(TYPE) $(PATTERN)

sweep: build
	CXX="$(CXX)" bash bench/sweep.sh $(N) $(PATTERN)

asan: build
	$(CXX) $(DBGFLAGS) -fsanitize=address -fno-omit-frame-pointer -o build/correctness_asan tests/correctness.cpp
	./build/correctness_asan

ubsan: build
	$(CXX) $(DBGFLAGS) -fsanitize=undefined -fno-sanitize-recover=all -o build/correctness_ubsan tests/correctness.cpp
	./build/correctness_ubsan

instrument: build
	$(CXX) $(CXXFLAGS) -DQDIST_INSTRUMENT -o build/instrument tests/adversarial.cpp
	./build/instrument

clean:
	rm -rf build
