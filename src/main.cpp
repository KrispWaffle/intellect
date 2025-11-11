#include <iostream>
#include <vector>
#include <memory>
#include "tensor.hpp"
#include "graph.hpp"

void test_basic_cse()
{
    auto a = make_tensor(1.0f);
    auto b = make_tensor(2.0f);

    auto x = a + b;
    auto y = a + b;
    auto z = x + y;

    z->render();
}

void test_non_const()
{
    auto a = make_tensor({2, 3}, {1,3,4,5,3,4});
    auto b = make_tensor({2, 3}, {1,3,4,5,3,4});
    auto c = a + b;
    auto x = a + b;
    auto z = c + x;
    z->render();
}
void test_mul_zero(){
    auto a = make_tensor({2, 3}, {1,3,4,5,3,4});
    auto b = make_tensor({2,3}, {0.0f});
    auto c = a*b;
    c->render();
}
int main()
{

    test_basic_cse();
    std::cout << "\n";
    test_non_const();
    std::cout << "\n";
    test_mul_zero();
    
}
