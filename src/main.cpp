#include <iostream>
#include <vector>
#include <memory>
#include "tensor.hpp"
#include "graph.hpp"


void test_basic_cse() {
    auto a = make_tensor({2,3}, 1.0f);
    auto b = make_tensor({2,3}, 2.0f);

    auto x = a + b;
    auto y = a + b; 
    auto z = x + y;

    z->render();
}



int main()
{

    test_basic_cse();


}
