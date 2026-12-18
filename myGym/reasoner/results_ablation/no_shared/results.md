# Reasoner evaluation

Checkpoint: `myGym/reasoner/checkpoints_ablation/no_shared/best_reasoner.pt` (epoch 23)


## dataset_test

1500 samples · objects per scene {3: 693, 4: 492, 5: 315}

| Method | Target acc. [%] | Target F1 [%] | Reference acc. [%] | Action exact [%] | Levenshtein ↓ | Task success [%] |
|---|---:|---:|---:|---:|---:|---:|
| Reasoner (ours) | 99.3 | 99.2 | 99.3 | 100.0 | 0.00 | 98.7 |
| Gesture only | 96.7 | 96.1 | 74.0 | – | – | – |
| Language only | 90.6 | 90.2 | 98.9 | 100.0 | 0.00 | 90.2 |
| Rule fusion | 99.0 | 98.7 | 100.0 | 100.0 | 0.00 | 99.0 |
| Reasoner, gestures shuffled | 91.2 | 90.9 | 98.2 | 100.0 | 0.00 | 90.3 |

Task success (target + reference + actions all correct) [%]; target accuracy in brackets.

| Level | n | Reasoner (ours) | Gesture only | Language only | Rule fusion | Reasoner, gestures shuffled |
|---|---:|---:|---:|---:|---:|---:|
| L1 basic | 382 | 99.7 (99.7) | – (98.4) | 90.1 (90.1) | 99.7 (99.7) | 90.6 (90.6) |
| L2 attributes | 377 | 99.2 (99.2) | – (97.3) | 90.2 (90.2) | 100.0 (100.0) | 93.1 (93.1) |
| L3 relational | 381 | 98.4 (99.5) | – (95.5) | 88.5 (88.5) | 96.3 (96.3) | 86.9 (87.1) |
| L4 two-gesture | 360 | 97.2 (98.9) | – (95.6) | 92.2 (93.9) | 100.0 (100.0) | 90.6 (94.2) |

Target accuracy [%] by information source (1268 language-unique / 232 gesture-dependent samples).

| Method | Language-unique | Gesture-dependent |
|---|---:|---:|
| Reasoner (ours) | 99.9 | 96.1 |
| Gesture only | 96.6 | 97.4 |
| Language only | 100.0 | 39.2 |
| Rule fusion | 100.0 | 93.5 |
| Reasoner, gestures shuffled | 97.8 | 55.2 |
