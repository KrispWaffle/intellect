# Compatibility shortcuts; tools/build.py delegates to CMake and CTest.
PYTHON ?= $(shell command -v python3 2>/dev/null || echo python)
BUILD = $(PYTHON) tools/build.py

.PHONY: all build test clean

all: build

build:
	$(BUILD) build

test:
	$(BUILD) test

clean:
	$(BUILD) clean
