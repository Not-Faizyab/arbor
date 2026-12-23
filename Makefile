# make            build ./arbor for this machine
# make ARCH=x86-64-v3   build for other machines
# make NET=file   build in a different network; NET= builds without one
# make test       run the tests
CXX ?= g++
ARCH ?= native
VERSION := 0.1
NET ?= $(wildcard nets/arbor.net)
EXE ?= arbor
CXXFLAGS := -std=c++20 -O3 -march=$(ARCH) -Wall -Wextra -DNDEBUG -DARBOR_VERSION='"$(VERSION)"' $(EXTRA)
ifneq ($(NET),)
CXXFLAGS += -DARBOR_NET='"$(abspath $(NET))"'
endif
SRC := $(wildcard src/*.cpp)
RULES := src/bitboard.cpp src/position.cpp src/movegen.cpp

$(EXE): $(SRC) $(wildcard src/*.h) $(NET) Makefile
	$(CXX) $(CXXFLAGS) -flto=auto -o $@ $(SRC) -lpthread

build/test_rules: tests/test_rules.cpp $(RULES) $(wildcard src/*.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_rules.cpp $(RULES) -lpthread

.PHONY: test clean
test: build/test_rules
	./build/test_rules

clean:
	rm -rf build arbor
