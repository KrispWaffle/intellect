#include <iostream>
#include <vector>
#include <memory>
#include "tensor.hpp"
#include "graph.hpp"


void test_const(){
    auto a = make_tensor({2,3},1.0f);
    auto b = make_tensor({2,3},2.0f);
    auto z  = a + b;
    auto h = z*a;
    h->render();
}


int main()
{
    test_const();
    


}
