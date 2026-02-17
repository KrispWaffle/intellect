CXX = g++
CXXFLAGS = -std=c++20 -g -Isrc
SRC = src/graph.cpp \
      src/main.cpp \
      src/tensor.cpp \
      src/linearize.cpp \
      src/render/codegen.cpp \
      src/render/codegen_c.cpp \
      src/render/codegen_llvm.cpp 

all: main

main: $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o main

clean:
	rm -f main *.o
