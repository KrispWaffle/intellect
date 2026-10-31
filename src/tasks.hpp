#ifndef INTELLECT_TASKS_HPP
#define INTELLECT_TASKS_HPP

#include <span>
#include <string_view>

enum class TaskKind { Example, Benchmark };
struct Task {
  std::string_view name;
  TaskKind kind;
  int (*run)(int, char **);
};

std::span<const Task> intellect_tasks();

#endif
