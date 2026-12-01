# Hyperbolic correctness benchmark (Step 79)

## dbpedia

| Check | Poincare emb. (n=3) | MuRP (n=3) | RotH (n=3) | OnT (released) | HiT (released) | OnT (TBox-trained) | HiT (TBox-trained) | K-Ont (ours) (n=3) |
|---|---|---|---|---|---|---|---|---|
| Held-out typing, leaf top-1 (%) | n/a | n/a | n/a | 60.7 [59.2, 62.2] | 27.5 [26.2, 29.0] | 63.3 [61.8, 64.9] | 35.2 [33.8, 36.8] | 91.2 ± 0.2 |
| Held-out typing, leaf MRR | n/a | n/a | n/a | 0.723 [0.712, 0.735] | 0.384 [0.371, 0.397] | 0.745 [0.734, 0.756] | 0.474 [0.462, 0.488] | 0.945 ± 0.001 |
| Held-out typing, leaf Hits@10 (%) | n/a | n/a | n/a | 92.6 [91.8, 93.4] | 59.7 [58.1, 61.2] | 94.6 [93.9, 95.4] | 72.7 [71.3, 74.1] | 99.4 ± 0.1 |
| Top class (9) top-1 (%) | n/a | n/a | n/a | 28.6 [27.3, 30.1] | 36.0 [34.5, 37.5] | 85.9 [84.9, 87.0] | 67.7 [66.1, 69.0] | 98.6 ± 0.1 |
| Mid class (70) top-1 (%) | n/a | n/a | n/a | 42.1 [40.5, 43.5] | 22.6 [21.4, 23.9] | 54.6 [53.0, 56.2] | 37.1 [35.6, 38.5] | 90.7 ± 0.7 |
| Hierarchy-consistent predictions (%) | n/a | n/a | n/a | 13.8 [12.7, 14.8] | 12.3 [11.3, 13.3] | 55.0 [53.5, 56.6] | 45.7 [44.1, 47.3] | 91.0 ± 0.5 |
| Unseen-class individuals, leaf top-1 (%) | n/a | n/a | n/a | 55.5 [50.9, 60.2] | 34.5 [30.0, 38.9] | 56.1 [51.4, 60.7] | 33.9 [29.5, 38.2] | 65.9 ± 1.6 |
| Unseen-class individuals, top class (%) | n/a | n/a | n/a | 39.1 [34.5, 43.4] | 36.6 [31.8, 40.9] | 84.5 [80.9, 87.9] | 68.2 [63.9, 72.7] | 89.9 ± 0.8 |
| Subsumption F1, individual is-a class (%) | n/a | n/a | n/a | 62.8 | 52.6 | 79.2 | 74.6 | 95.6 ± 0.6 |
| Order: TBox child farther out than parent (%) | 93.9 ± 0.8 | 55.8 ± 1.7 | 52.6 ± 3.7 | 93.1 [90.0, 95.9] | 86.9 [83.0, 90.3] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 ± 0.0 |
| Order: held-out individual farther out than its class (%) | n/a | n/a | n/a | 3.1 [2.6, 3.7] | 49.9 [48.4, 51.4] | 0.4 [0.2, 0.7] | 27.4 [26.0, 28.8] | 100.0 ± 0.0 |
| Order: training individual farther out than its class (%) | 100.0 ± 0.0 | 37.3 ± 1.0 | 24.2 ± 2.0 | 3.3 [2.7, 4.0] | 48.6 [46.9, 50.4] | 0.4 [0.2, 0.7] | 27.0 [25.5, 28.6] | 100.0 ± 0.0 |
| Depth: Spearman(level, distance from origin) | n/a | n/a | n/a | -0.398 | 0.069 | -0.371 | -0.024 | 0.443 ± 0.000 |
| 10 nearest held-out individuals, same leaf class (%) | n/a | n/a | n/a | 44.0 [43.1, 44.9] | 36.7 [35.7, 37.7] | 53.6 [52.7, 54.5] | 41.6 [40.6, 42.7] | 88.9 ± 0.1 |
| 10 nearest held-out individuals, same top branch (%) | n/a | n/a | n/a | 88.7 [88.1, 89.3] | 88.6 [88.0, 89.3] | 92.3 [91.8, 92.8] | 90.0 [89.5, 90.7] | 98.9 ± 0.1 |
| Graph from distances, MAP: TBox + training individuals | 0.787 ± 0.003 | 0.126 ± 0.001 | 0.001 ± 0.000 | 0.044 [0.040, 0.048] | 0.084 [0.078, 0.090] | 0.059 [0.053, 0.066] | 0.077 [0.071, 0.083] | 0.141 ± 0.002 |
| Graph from distances, MAP: TBox + held-out individuals | n/a | n/a | n/a | 0.035 [0.032, 0.039] | 0.069 [0.064, 0.074] | 0.046 [0.042, 0.052] | 0.060 [0.056, 0.065] | 0.108 ± 0.001 |
| Spearman(shortest path, distance): held-out graph | n/a | n/a | n/a | -0.098 | 0.176 | -0.122 | 0.084 | 0.324 ± 0.008 |

Chance for the neighbour check: same leaf 0.5%, same top branch 36.8%. Single runs show [95% bootstrap interval]; several seeds show mean ± sd.

Paired bootstrap, K-Ont seed 0 minus each model, held-out leaf top-1 (percentage points, 95% interval):

- test: kont_s0 - ont0: +30.8 [+29.3, +32.3]
- test: kont_s0 - hit0: +63.9 [+62.4, +65.5]
- test: kont_s0 - ont: +28.1 [+26.6, +29.6]
- test: kont_s0 - hit: +56.2 [+54.6, +57.8]
- test: kont_s0 - kont_s1: +0.4 [-0.3, +1.0]
- test: kont_s0 - kont_s2: +0.4 [-0.2, +1.0]
- unseen: kont_s0 - ont0: +12.7 [+8.2, +17.3]
- unseen: kont_s0 - hit0: +33.6 [+28.0, +39.1]
- unseen: kont_s0 - ont: +12.0 [+7.5, +16.6]
- unseen: kont_s0 - hit: +34.3 [+28.9, +39.8]
- unseen: kont_s0 - kont_s1: +3.6 [+1.4, +5.9]
- unseen: kont_s0 - kont_s2: +3.2 [+0.9, +5.5]

## wordnet

| Check | Poincare emb. (n=3) | MuRP (n=3) | RotH (n=3) | OnT (released) | HiT (released) | OnT (TBox-trained) | K-Ont (ours) (n=3) |
|---|---|---|---|---|---|---|---|
| Held-out typing, leaf top-1 (%) | n/a | n/a | n/a | 21.3 [19.2, 23.4] | 12.9 [11.2, 14.9] | 18.7 [16.6, 20.9] | 50.8 ± 0.9 |
| Held-out typing, leaf MRR | n/a | n/a | n/a | 0.302 [0.281, 0.322] | 0.180 [0.161, 0.199] | 0.312 [0.292, 0.331] | 0.609 ± 0.010 |
| Held-out typing, leaf Hits@10 (%) | n/a | n/a | n/a | 47.3 [44.4, 50.1] | 27.1 [24.7, 29.6] | 55.4 [52.8, 58.0] | 81.3 ± 2.3 |
| Subsumption F1, individual is-a class (%) | n/a | n/a | n/a | 59.6 | 60.4 | 75.6 | 91.9 ± 0.4 |
| Order: TBox child farther out than parent (%) | 90.2 ± 0.1 | 78.8 ± 0.1 | 36.0 ± 0.7 | 56.0 [55.7, 56.4] | 68.7 [68.4, 69.0] | 92.7 [92.5, 92.9] | 96.3 ± 0.1 |
| Order: held-out individual farther out than its class (%) | n/a | n/a | n/a | 44.2 [41.4, 46.6] | 50.4 [47.7, 53.0] | 89.7 [88.1, 91.4] | 100.0 ± 0.0 |
| Order: training individual farther out than its class (%) | 95.6 ± 0.4 | 85.0 ± 0.7 | 43.3 ± 1.6 | 41.6 [39.9, 43.2] | 50.4 [48.6, 52.0] | 89.8 [88.8, 90.9] | 100.0 ± 0.0 |
| Depth: Spearman(level, distance from origin) | n/a | n/a | n/a | 0.118 | 0.246 | 0.366 | 0.350 ± 0.007 |
| 10 nearest held-out individuals, same leaf class (%) | n/a | n/a | n/a | 26.8 [25.3, 28.2] | 27.5 [25.8, 29.0] | 25.4 [23.9, 26.8] | 48.7 ± 0.3 |
| 10 nearest held-out individuals, same top branch (%) | n/a | n/a | n/a | 72.7 [71.0, 74.3] | 78.6 [76.9, 80.1] | 74.4 [72.7, 75.9] | 88.0 ± 0.1 |
| Graph from distances, MAP: TBox + training individuals | 0.146 ± 0.001 | 0.310 ± 0.003 | 0.000 ± 0.000 | 0.092 [0.088, 0.097] | 0.066 [0.062, 0.070] | 0.113 [0.108, 0.118] | 0.121 ± 0.000 |
| Graph from distances, MAP: TBox + held-out individuals | n/a | n/a | n/a | 0.099 [0.093, 0.105] | 0.071 [0.067, 0.076] | 0.109 [0.104, 0.115] | 0.135 ± 0.001 |
| Spearman(shortest path, distance): held-out graph | n/a | n/a | n/a | 0.175 | 0.205 | 0.244 | 0.219 ± 0.009 |

Chance for the neighbour check: same leaf 1.6%, same top branch 26.7%. Single runs show [95% bootstrap interval]; several seeds show mean ± sd.

Paired bootstrap, K-Ont seed 0 minus each model, held-out leaf top-1 (percentage points, 95% interval):

- test: kont_s0 - ont0: +30.7 [+27.6, +33.6]
- test: kont_s0 - hit0: +39.1 [+36.0, +42.0]
- test: kont_s0 - ont: +33.4 [+30.5, +36.6]
- test: kont_s0 - kont_s1: +1.9 [-0.1, +3.9]
- test: kont_s0 - kont_s2: +1.9 [-0.2, +4.0]
