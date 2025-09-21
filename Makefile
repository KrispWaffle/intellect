CXX = g++
CXXFLAGS = -g -fimplicit-constexpr
SRC = src/graph.cpp \
      src/main.cpp \
      src/tensor.cpp

all: main

main: $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o main

clean:
	rm -f main *.o
