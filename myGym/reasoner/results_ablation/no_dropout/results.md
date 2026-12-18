# Reasoner evaluation

Checkpoint: `myGym/reasoner/checkpoints_ablation/no_dropout/best_reasoner.pt` (epoch 6)


## dataset_test

1500 samples · objects per scene {3: 693, 4: 492, 5: 315}

| Method | Target acc. [%] | Target F1 [%] | Reference acc. [%] | Action exact [%] | Levenshtein ↓ | Task success [%] |
|---|---:|---:|---:|---:|---:|---:|
| Reasoner (ours) | 99.9 | 99.9 | 100.0 | 100.0 | 0.00 | 99.9 |
| Gesture only | 96.7 | 96.1 | 74.0 | – | – | – |
| Language only | 90.6 | 90.2 | 98.9 | 100.0 | 0.00 | 90.2 |
| Rule fusion | 99.0 | 98.7 | 100.0 | 100.0 | 0.00 | 99.0 |
| Reasoner, gestures shuffled | 64.3 | 63.1 | 92.9 | 95.6 | 0.13 | 56.7 |

Task success (target + reference + actions all correct) [%]; target accuracy in brackets.

| Level | n | Reasoner (ours) | Gesture only | Language only | Rule fusion | Reasoner, gestures shuffled |
|---|---:|---:|---:|---:|---:|---:|
| L1 basic | 382 | 100.0 (100.0) | – (98.4) | 90.1 (90.1) | 99.7 (99.7) | 69.6 (73.0) |
| L2 attributes | 377 | 100.0 (100.0) | – (97.3) | 90.2 (90.2) | 100.0 (100.0) | 61.8 (65.0) |
| L3 relational | 381 | 99.7 (99.7) | – (95.5) | 88.5 (88.5) | 96.3 (96.3) | 50.4 (56.2) |
| L4 two-gesture | 360 | 99.7 (99.7) | – (95.6) | 92.2 (93.9) | 100.0 (100.0) | 44.4 (63.1) |

Target accuracy [%] by information source (1268 language-unique / 232 gesture-dependent samples).

| Method | Language-unique | Gesture-dependent |
|---|---:|---:|
| Reasoner (ours) | 100.0 | 99.1 |
| Gesture only | 96.6 | 97.4 |
| Language only | 100.0 | 39.2 |
| Rule fusion | 100.0 | 93.5 |
| Reasoner, gestures shuffled | 69.7 | 34.9 |
