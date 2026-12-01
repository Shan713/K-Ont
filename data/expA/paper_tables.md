# Experiment A: paper tables

## K-Ont (final recipe) vs the best model of each family, per test set

| Dataset | Set | n | K-Ont | OnT family | KG embeddings | Graph neural networks | SBERT zero-shot | Trained on K-Ont's rows |
|---|---|---|---|---|---|---|---|---|
| dbpedia | T1|unseen | 3000 | 0.906 | ont0 0.610 (+0.296 [+0.282, +0.310] win) | n/a | gat 0.753 (+0.153 [+0.143, +0.164] win) | sbert 0.780 (+0.126 [+0.116, +0.137] win) | bienc 0.950 (-0.044 [-0.050, -0.039] loss) |
| dbpedia | T1|unseen_class | 440 | 0.702 | ont0 0.578 (+0.124 [+0.093, +0.156] win) | n/a | gat 0.252 (+0.450 [+0.413, +0.486] win) | sbert 0.758 (-0.056 [-0.084, -0.028] loss) | hit 0.716 (-0.014 [-0.021, -0.007] loss) |
| dbpedia | T3|unseen | 3000 | 0.737 | ont 0.722 (+0.015 [+0.000, +0.030] win) | n/a | gat 0.023 (+0.714 [+0.703, +0.724] win) | sbert 0.181 (+0.555 [+0.543, +0.567] win) | bienc 0.808 (-0.072 [-0.083, -0.061] loss) |
| wordnet | T1|seen | 315 | 0.374 | ont 0.260 (+0.114 [+0.075, +0.153] win) | rotate 0.287 (+0.087 [+0.028, +0.146] win) | gat 0.526 (-0.152 [-0.199, -0.103] loss) | sbert 0.178 (+0.195 [+0.152, +0.237] win) | bienc 0.508 (-0.134 [-0.176, -0.091] loss) |
| wordnet | T1|unseen | 1365 | 0.503 | ont 0.355 (+0.148 [+0.128, +0.170] win) | n/a | gat 0.620 (-0.116 [-0.139, -0.093] loss) | sbert 0.261 (+0.242 [+0.219, +0.263] win) | bienc 0.588 (-0.084 [-0.103, -0.065] loss) |
| wordnet | T2|seen | 578 | 0.557 | ont 0.342 (+0.215 [+0.189, +0.243] win) | rotate 0.161 (+0.396 [+0.356, +0.437] win) | gat 0.499 (+0.057 [+0.023, +0.091] win) | sbert 0.351 (+0.206 [+0.180, +0.233] win) | bienc 0.751 (-0.195 [-0.219, -0.169] loss) |
| wordnet | T2|unseen | 594 | 0.623 | ont 0.399 (+0.224 [+0.196, +0.255] win) | n/a | gat 0.552 (+0.071 [+0.037, +0.106] win) | sbert 0.402 (+0.221 [+0.191, +0.250] win) | bienc 0.839 (-0.216 [-0.239, -0.193] loss) |
| wordnet | T3|unseen | 3000 | 0.092 | ont 0.027 (+0.064 [+0.059, +0.070] win) | n/a | gat 0.020 (+0.072 [+0.067, +0.078] win) | sbert 0.004 (+0.088 [+0.082, +0.094] win) | hit 0.181 (-0.089 [-0.097, -0.081] loss) |
| aifb | T1|seen | 9 | 0.691 | bx 0.856 (-0.166 [-0.250, -0.073] loss) | complex 0.938 (-0.248 [-0.309, -0.194] loss) | compgcn 0.946 (-0.255 [-0.317, -0.194] loss) | sbert 0.023 (+0.668 [+0.524, +0.777] win) | hit 0.654 (+0.037 [-0.137, +0.221] tie) |
| aifb | T1|unseen | 53 | 0.893 | bx 0.893 (-0.000 [-0.063, +0.058] tie) | n/a | gat 0.728 (+0.165 [+0.063, +0.276] win) | sbert 0.144 (+0.749 [+0.681, +0.812] win) | hit 0.884 (+0.008 [-0.037, +0.056] tie) |
| aifb | T2|seen | 242 | 0.256 | ont0 0.187 (+0.068 [+0.029, +0.108] win) | complex 0.105 (+0.151 [+0.110, +0.193] win) | sage 0.248 (+0.007 [-0.033, +0.050] tie) | sbert 0.258 (-0.003 [-0.045, +0.039] tie) | bienc 0.190 (+0.066 [+0.036, +0.096] win) |
| aifb | T2|unseen | 462 | 0.251 | ont0 0.239 (+0.013 [-0.019, +0.046] tie) | n/a | sage 0.224 (+0.027 [-0.000, +0.055] tie) | sbert 0.317 (-0.065 [-0.098, -0.033] loss) | bienc 0.280 (-0.029 [-0.054, -0.004] loss) |
| aifb | T3|unseen | 64 | 0.882 | bx 0.610 (+0.272 [+0.203, +0.345] win) | n/a | gat 0.451 (+0.431 [+0.339, +0.521] win) | sbert 0.078 (+0.804 [+0.744, +0.854] win) | hit 0.835 (+0.047 [-0.004, +0.105] tie) |
| mutag | T2|seen | 241 | 0.330 | bx 0.346 (-0.016 [-0.044, +0.011] tie) | rotate 0.397 (-0.067 [-0.103, -0.029] loss) | sage 0.586 (-0.256 [-0.301, -0.209] loss) | sbert 0.198 (+0.132 [+0.088, +0.176] win) | bienc 0.434 (-0.104 [-0.164, -0.046] loss) |
| mutag | T2|unseen | 567 | 0.329 | bx 0.355 (-0.026 [-0.046, -0.008] loss) | n/a | sage 0.534 (-0.205 [-0.235, -0.175] loss) | sbert 0.185 (+0.144 [+0.116, +0.170] win) | bienc 0.416 (-0.087 [-0.123, -0.051] loss) |
| battery | T2|seen | 1028 | 0.953 | bx 0.937 (+0.016 [+0.007, +0.024] win) | transe 0.282 (+0.671 [+0.644, +0.698] win) | sage 0.291 (+0.662 [+0.633, +0.690] win) | sbert 0.261 (+0.692 [+0.666, +0.716] win) | bienc 0.995 (-0.042 [-0.051, -0.034] loss) |
| battery | T2|unseen | 1480 | 0.951 | bx 0.933 (+0.017 [+0.011, +0.024] win) | n/a | gat 0.311 (+0.640 [+0.617, +0.664] win) | sbert 0.261 (+0.690 [+0.668, +0.709] win) | bienc 0.990 (-0.039 [-0.046, -0.032] loss) |

## Tally (K-Ont vs best of family; n/a = no model of that family can answer the set)

| Family | win | tie | loss | n/a |
|---|---|---|---|---|
| OnT family | 12 | 3 | 2 | 0 |
| KG embeddings | 4 | 0 | 2 | 11 |
| Graph neural networks | 10 | 2 | 5 | 0 |
| SBERT zero-shot | 14 | 1 | 2 | 0 |
| Trained on K-Ont's rows | 1 | 3 | 13 | 0 |
| All baselines not trained on K-Ont's rows | 8 | 2 | 7 | 0 |
| All baselines | 0 | 3 | 14 | 0 |

## Coverage: test sets each method can answer (of 17)

| Method | sets |
|---|---|
| kanc | 17 |
| ont0 | 17 |
| ont | 17 |
| bx | 17 |
| transe | 6 |
| rotate | 6 |
| complex | 6 |
| rgcn | 6 |
| compgcn | 6 |
| joie | 6 |
| sage | 17 |
| gat | 17 |
| sbert | 17 |
| hit | 17 |
| bienc | 17 |

## Geometry decision test: hyperbolic minus Euclidean (same rows, loss, steps, start, dim)

| Dataset | Set | Pair | Hyperbolic | Euclidean | diff [95%] | verdict |
|---|---|---|---|---|---|---|
| dbpedia | T1|unseen | SBERT start, 384-d | 0.949 | 0.950 | -0.001 [-0.003, +0.001] | tie |
| dbpedia | T1|unseen | OnT start, 384-d | 0.948 | 0.951 | -0.002 [-0.005, -0.000] | loss |
| dbpedia | T1|unseen | SBERT start, 32-d | 0.944 | 0.948 | -0.004 [-0.006, -0.001] | loss |
| dbpedia | T1|unseen_class | SBERT start, 384-d | 0.717 | 0.710 | +0.007 [-0.001, +0.016] | tie |
| dbpedia | T1|unseen_class | OnT start, 384-d | 0.723 | 0.721 | +0.002 [-0.006, +0.010] | tie |
| dbpedia | T1|unseen_class | SBERT start, 32-d | 0.607 | 0.626 | -0.019 [-0.032, -0.006] | loss |
| dbpedia | T3|unseen | SBERT start, 384-d | 0.802 | 0.808 | -0.007 [-0.011, -0.003] | loss |
| dbpedia | T3|unseen | OnT start, 384-d | 0.801 | 0.808 | -0.007 [-0.011, -0.003] | loss |
| dbpedia | T3|unseen | SBERT start, 32-d | 0.841 | 0.811 | +0.030 [+0.025, +0.034] | win |
| wordnet | T1|seen | SBERT start, 384-d | 0.496 | 0.508 | -0.011 [-0.029, +0.007] | tie |
| wordnet | T1|seen | OnT start, 384-d | 0.487 | 0.498 | -0.011 [-0.027, +0.004] | tie |
| wordnet | T1|seen | SBERT start, 32-d | 0.351 | 0.381 | -0.030 [-0.049, -0.012] | loss |
| wordnet | T1|unseen | SBERT start, 384-d | 0.594 | 0.588 | +0.006 [-0.003, +0.015] | tie |
| wordnet | T1|unseen | OnT start, 384-d | 0.598 | 0.601 | -0.003 [-0.011, +0.005] | tie |
| wordnet | T1|unseen | SBERT start, 32-d | 0.471 | 0.484 | -0.013 [-0.023, -0.003] | loss |
| wordnet | T2|seen | SBERT start, 384-d | 0.751 | 0.751 | +0.000 [-0.009, +0.010] | tie |
| wordnet | T2|seen | OnT start, 384-d | 0.762 | 0.756 | +0.005 [-0.004, +0.016] | tie |
| wordnet | T2|seen | SBERT start, 32-d | 0.704 | 0.700 | +0.004 [-0.009, +0.016] | tie |
| wordnet | T2|unseen | SBERT start, 384-d | 0.831 | 0.839 | -0.008 [-0.018, +0.001] | tie |
| wordnet | T2|unseen | OnT start, 384-d | 0.834 | 0.843 | -0.008 [-0.017, +0.001] | tie |
| wordnet | T2|unseen | SBERT start, 32-d | 0.795 | 0.792 | +0.003 [-0.009, +0.015] | tie |
| wordnet | T3|unseen | SBERT start, 384-d | 0.069 | 0.071 | -0.002 [-0.004, +0.000] | tie |
| wordnet | T3|unseen | OnT start, 384-d | 0.071 | 0.072 | -0.002 [-0.004, +0.000] | tie |
| wordnet | T3|unseen | SBERT start, 32-d | 0.062 | 0.061 | +0.001 [-0.001, +0.004] | tie |
| aifb | T1|seen | SBERT start, 384-d | 0.620 | 0.542 | +0.078 [-0.037, +0.204] | tie |
| aifb | T1|seen | OnT start, 384-d | 0.528 | 0.571 | -0.043 [-0.158, +0.043] | tie |
| aifb | T1|seen | SBERT start, 32-d | 0.730 | 0.636 | +0.095 [+0.002, +0.191] | win |
| aifb | T1|unseen | SBERT start, 384-d | 0.840 | 0.814 | +0.026 [-0.031, +0.085] | tie |
| aifb | T1|unseen | OnT start, 384-d | 0.794 | 0.814 | -0.019 [-0.075, +0.029] | tie |
| aifb | T1|unseen | SBERT start, 32-d | 0.902 | 0.810 | +0.092 [+0.049, +0.138] | win |
| aifb | T2|seen | SBERT start, 384-d | 0.223 | 0.190 | +0.033 [+0.016, +0.051] | win |
| aifb | T2|seen | OnT start, 384-d | 0.203 | 0.200 | +0.004 [-0.011, +0.018] | tie |
| aifb | T2|seen | SBERT start, 32-d | 0.197 | 0.203 | -0.007 [-0.025, +0.012] | tie |
| aifb | T2|unseen | SBERT start, 384-d | 0.284 | 0.280 | +0.004 [-0.018, +0.026] | tie |
| aifb | T2|unseen | OnT start, 384-d | 0.264 | 0.266 | -0.002 [-0.021, +0.017] | tie |
| aifb | T2|unseen | SBERT start, 32-d | 0.246 | 0.246 | -0.000 [-0.016, +0.015] | tie |
| aifb | T3|unseen | SBERT start, 384-d | 0.907 | 0.779 | +0.128 [+0.068, +0.193] | win |
| aifb | T3|unseen | OnT start, 384-d | 0.863 | 0.751 | +0.113 [+0.060, +0.169] | win |
| aifb | T3|unseen | SBERT start, 32-d | 0.907 | 0.765 | +0.142 [+0.097, +0.191] | win |
| mutag | T2|seen | SBERT start, 384-d | 0.387 | 0.434 | -0.048 [-0.077, -0.019] | loss |
| mutag | T2|seen | OnT start, 384-d | 0.460 | 0.424 | +0.037 [-0.007, +0.080] | tie |
| mutag | T2|seen | SBERT start, 32-d | 0.404 | 0.425 | -0.021 [-0.045, +0.002] | tie |
| mutag | T2|unseen | SBERT start, 384-d | 0.389 | 0.416 | -0.027 [-0.049, -0.006] | loss |
| mutag | T2|unseen | OnT start, 384-d | 0.482 | 0.432 | +0.050 [+0.023, +0.076] | win |
| mutag | T2|unseen | SBERT start, 32-d | 0.408 | 0.434 | -0.026 [-0.041, -0.010] | loss |
| battery | T2|seen | SBERT start, 384-d | 0.984 | 0.995 | -0.011 [-0.015, -0.006] | loss |
| battery | T2|seen | OnT start, 384-d | 0.979 | 0.995 | -0.016 [-0.021, -0.012] | loss |
| battery | T2|seen | SBERT start, 32-d | 0.885 | 0.984 | -0.099 [-0.112, -0.087] | loss |
| battery | T2|unseen | SBERT start, 384-d | 0.982 | 0.990 | -0.008 [-0.012, -0.005] | loss |
| battery | T2|unseen | OnT start, 384-d | 0.979 | 0.992 | -0.013 [-0.017, -0.010] | loss |
| battery | T2|unseen | SBERT start, 32-d | 0.876 | 0.981 | -0.105 [-0.116, -0.094] | loss |

| Pair | win | tie | loss |
|---|---|---|---|
| SBERT start, 384-d | 2 | 10 | 5 |
| OnT start, 384-d | 2 | 11 | 4 |
| SBERT start, 32-d | 4 | 6 | 7 |
