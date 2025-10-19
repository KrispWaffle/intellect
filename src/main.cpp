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

void test_non_const(){
    auto a = make_tensor({2,3}, static_cast<float*>(new float[4]{1,2,3,4}));
    auto b = make_tensor({2,3}, static_cast<float*>(new float[4]{1,2,3,4}));
    auto c = a+b;
    c->render();
}


int main()
{

    test_basic_cse();
    test_non_const();

}
