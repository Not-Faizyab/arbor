# make            build ./arbor for this machine
# make ARCH=x86-64-v3   build for other machines
# make NET=file   build in a different network; NET= builds without one
# make test       run the tests
CXX ?= g++
ARCH ?= native
VERSION := 0.1
NET ?= $(wildcard nets/arbor.net)
POLICY ?= $(wildcard nets/arbor.policy)
EXE ?= arbor
CXXFLAGS := -std=c++20 -O3 -march=$(ARCH) -ffp-contract=off -Wall -Wextra -DNDEBUG -DARBOR_VERSION='"$(VERSION)"' $(EXTRA)
ifneq ($(NET),)
CXXFLAGS += -DARBOR_NET='"$(abspath $(NET))"'
endif
ifneq ($(POLICY),)
CXXFLAGS += -DARBOR_POLICY='"$(abspath $(POLICY))"'
endif
SRC := $(wildcard src/*.cpp)
RULES := src/bitboard.cpp src/position.cpp src/movegen.cpp

$(EXE): $(SRC) $(wildcard src/*.h) $(NET) $(POLICY) Makefile
	$(CXX) $(CXXFLAGS) -flto=auto -o $@ $(SRC) -lpthread

build/test_rules: tests/test_rules.cpp $(RULES) $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_rules.cpp $(RULES) -lpthread

build/test_engine: tests/test_engine.cpp $(SRC) $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_engine.cpp $(filter-out src/main.cpp,$(SRC)) -lpthread

build/train: tools/train.cpp src/nnue.cpp src/bitboard.cpp $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) -std=c++20 -O3 -ffast-math -march=$(ARCH) -Wall -Wextra $(EXTRA) -o $@ tools/train.cpp src/nnue.cpp src/bitboard.cpp -lpthread

build/convert: tools/convert.cpp $(RULES) $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ tools/convert.cpp $(RULES) -lpthread

build/train_policy: tools/train_policy.cpp src/policy.cpp src/nnue.cpp $(RULES) $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) -std=c++20 -O3 -ffast-math -march=$(ARCH) -Wall -Wextra $(EXTRA) -o $@ tools/train_policy.cpp src/policy.cpp src/nnue.cpp $(RULES) -lpthread

build/tune: tools/tune.cpp $(SRC) $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -DARBOR_TUNE -o $@ tools/tune.cpp $(filter-out src/main.cpp,$(SRC)) -lpthread

build/mine: tools/mine.cpp src/fortress.cpp $(RULES) $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ tools/mine.cpp src/fortress.cpp $(RULES) -lpthread

.PHONY: test clean
test: build/test_rules build/test_engine
	./build/test_rules
	./build/test_engine

clean:
	rm -rf build arbor
