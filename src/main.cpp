#include <iostream>
#include <vector>
#include <memory>
#include "tensor.hpp"
#include "graph.hpp"

int main()
{
    auto a = make_tensor({2, 3});
    auto b = make_tensor({2, 3});
    auto z = a+b;
    
    z->render();


}
