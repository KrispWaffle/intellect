#include <iostream>
#include <vector>
#include <memory>
#include "tensor.hpp"
#include "graph.hpp"

void test_basic_cse()
{
    
    auto a = tensor(1.0);
    auto b = tensor(2.0);

    auto x = a + b;
    auto y = a + b;
    auto z = x + y;

    z->render();
}

void test_non_const()
{
    auto a = tensor({2, 3}, {1,3,4,5,3,4});
    auto b = tensor({2, 3}, {1,3,4,5,3,4});
    auto c = a + b;
    auto x = a + b;
    auto z = c + x;
    z->render();
}
void test_mul_zero(){
    auto a = tensor({2, 3}, {1,3,4,5,3,4});
    auto b = tensor(0.0f);
    auto c = a*b;
    c->render();
}
void test_add_zero(){
    auto a = tensor({2, 3}, {1,3,4,5,3,4});
    auto b = tensor(0.0f);
    auto c = a+b;
    c->render();
}
void test_mul_one(){
    auto a = tensor({2, 3}, {1,3,4,5,3,4});
    auto b = tensor(0.0f);
    auto c = a*b;
    c->render();
}
void test_self_sub(){
    auto a = tensor({2, 3}, {1,3,4,5,3,4});
    auto b = tensor({2, 3}, {1,3,4,5,3,4});
    auto c = a-b;
    c->render();
}
int main()
{
    test_basic_cse();
    std::cout << "\n";
    test_non_const();
    std::cout << "\n";
    test_mul_zero();
    std::cout << "\n";
    test_add_zero();
    std::cout << "\n";
    test_mul_one();
    std::cout << "\n";
    test_self_sub();
    std::cout << "\n";


    
}
