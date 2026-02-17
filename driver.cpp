#include <iostream>


extern "C" void forward_pass(float* inputs, float* weights, float* bias, float* output);

int main() {
    // 1. Setup Data
    float inputs[]  = {1.5f, 2.0f, 3.5f};
    float weights[] = {0.5f, 0.1f, -0.5f};
    float bias[]    = {0.1f, 0.1f, 0.1f};
    float output[3] = {0.0f, 0.0f, 0.0f};

    std::cout << "running kernel" << std::endl;
    forward_pass(inputs, weights, bias, output);

    std::cout << "result: [ ";
    for(int i = 0; i < 3; i++) {
        std::cout << output[i] << " ";
    }
    std::cout << "]" << std::endl;

    return 0;
}
