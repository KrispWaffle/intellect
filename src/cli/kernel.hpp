#ifndef INTELLECT_CLI_KERNEL_HPP
#define INTELLECT_CLI_KERNEL_HPP

#include "intellect.hpp"
#include "cli/kernel_entry.hpp"

int intellect_kernel_command(int argc, char **argv, TensorPtr user_kernel = {});

#endif
