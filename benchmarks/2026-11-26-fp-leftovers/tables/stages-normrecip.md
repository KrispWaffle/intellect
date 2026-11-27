| program | pass | all stages main -> normrecip ms | ratio | classes (share of main): normrecip / main |
|---|---:|---:|---:|---|
| suite_llm | 1 | 74.65 -> 73.86 | 0.9894 | mul_1x960 (8.1%): 0.850 |
| suite_llm | 2 | 74.67 -> 73.92 | 0.9899 | mul_1x960 (8.1%): 0.854; add_1x960 (3.6%): 1.023 |
| suite_training | 1 | 16.64 -> 16.52 | 0.9928 | add_32 (7.0%): 0.960; reduce_sum_32 (5.1%): 0.968; sub_32 (3.4%): 0.960; matmul_2x16x16 (3.1%): 1.032 |
| suite_training | 2 | 16.61 -> 16.41 | 0.9875 | add_32 (7.0%): 0.964; reduce_sum_32 (5.2%): 0.953; sub_32 (3.4%): 0.971; matmul_2x16x16 (3.1%): 0.977 |
| transformer | 1 | 154.15 -> 152.21 | 0.9874 | reduce_sum_32 (6.7%): 0.912; sub_32 (4.2%): 0.938; reduce_sum_16x1 (3.8%): 1.032 |
| transformer | 2 | 154.16 -> 152.28 | 0.9878 | reduce_sum_32 (6.7%): 0.910; sub_32 (4.2%): 0.939; reduce_sum_16x1 (3.8%): 1.022 |
