CXX = g++
CXXFLAGS =  -fimplicit-constexpr -std=c++20 -g 
SRC = src/graph.cpp \
      src/main.cpp \
      src/tensor.cpp \
	  src/graph.hpp \
      src/tensor.hpp

all: main

main: $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o main

clean:
	rm -f main *.o
