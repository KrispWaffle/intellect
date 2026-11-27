| program | pass | all stages main -> normrecip ms | ratio | classes (share of main): normrecip / main |
|---|---:|---:|---:|---|
| suite_llm | 1 | 98.32 -> 97.55 | 0.9922 | mul_1x960 (7.2%): 0.934; add_1x960 (4.1%): 0.979 |
| suite_llm | 2 | 98.42 -> 98.23 | 0.9981 | mul_1x960 (7.3%): 0.932 |
| suite_training | 1 | 22.19 -> 22.10 | 0.9961 | add_16x32 (4.6%): 0.972 |
| suite_training | 2 | 22.19 -> 22.23 | 1.0018 | reduce_sum_32 (5.0%): 1.032 |
| transformer | 1 | 203.02 -> 203.50 | 1.0023 | - |
| transformer | 2 | 204.02 -> 203.43 | 0.9971 | - |
