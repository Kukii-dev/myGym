# Reasoner evaluation

Checkpoint: `myGym/reasoner/checkpoints/best_reasoner.pt` (epoch 10)


## dataset_test

1500 samples · objects per scene {3: 693, 4: 492, 5: 315}

| Method | Target acc. [%] | Target F1 [%] | Reference acc. [%] | Action exact [%] | Levenshtein ↓ | Task success [%] |
|---|---:|---:|---:|---:|---:|---:|
| Reasoner | 99.7 | 99.7 | 100.0 | 100.0 | 0.00 | 99.7 |
| Gesture only | 96.7 | 96.1 | 74.0 | – | – | – |
| Language only | 90.6 | 90.2 | 98.9 | 100.0 | 0.00 | 90.2 |
| Rule fusion | 99.0 | 98.7 | 100.0 | 100.0 | 0.00 | 99.0 |
| Reasoner, gestures shuffled | 89.2 | 89.0 | 98.7 | 100.0 | 0.00 | 88.8 |

Task success (target + reference + actions all correct) [%]; target accuracy in brackets.

| Level | n | Reasoner | Gesture only | Language only | Rule fusion | Reasoner, gestures shuffled |
|---|---:|---:|---:|---:|---:|---:|
| L1 basic | 382 | 99.7 (99.7) | – (98.4) | 90.1 (90.1) | 99.7 (99.7) | 90.6 (90.6) |
| L2 attributes | 377 | 100.0 (100.0) | – (97.3) | 90.2 (90.2) | 100.0 (100.0) | 90.2 (90.2) |
| L3 relational | 381 | 99.5 (99.5) | – (95.5) | 88.5 (88.5) | 96.3 (96.3) | 82.9 (82.9) |
| L4 two-gesture | 360 | 99.7 (99.7) | – (95.6) | 92.2 (93.9) | 100.0 (100.0) | 91.7 (93.3) |

Target accuracy [%] by information source (1268 language-unique / 232 gesture-dependent samples).

| Method | Language-unique | Gesture-dependent |
|---|---:|---:|
| Reasoner | 100.0 | 98.3 |
| Gesture only | 96.6 | 97.4 |
| Language only | 100.0 | 39.2 |
| Rule fusion | 100.0 | 93.5 |
| Reasoner, gestures shuffled | 97.7 | 42.7 |

![levels](dataset_test_levels.png)

![actions](dataset_test_actions.png)

![examples](dataset_test_examples.png)


## dataset_test_many_objects

600 samples · objects per scene {6: 285, 7: 315}

| Method | Target acc. [%] | Target F1 [%] | Reference acc. [%] | Action exact [%] | Levenshtein ↓ | Task success [%] |
|---|---:|---:|---:|---:|---:|---:|
| Reasoner | 99.5 | 99.5 | 99.8 | 100.0 | 0.00 | 99.3 |
| Gesture only | 94.8 | 94.6 | 66.0 | – | – | – |
| Language only | 84.8 | 85.2 | 97.2 | 100.0 | 0.00 | 84.0 |
| Rule fusion | 98.5 | 98.6 | 99.8 | 100.0 | 0.00 | 98.3 |
| Reasoner, gestures shuffled | 80.8 | 80.9 | 96.5 | 100.0 | 0.00 | 79.5 |

Task success (target + reference + actions all correct) [%]; target accuracy in brackets.

| Level | n | Reasoner | Gesture only | Language only | Rule fusion | Reasoner, gestures shuffled |
|---|---:|---:|---:|---:|---:|---:|
| L2 attributes | 202 | 99.5 (99.5) | – (95.0) | 81.7 (81.7) | 99.5 (99.5) | 82.2 (82.2) |
| L3 relational | 186 | 98.9 (98.9) | – (97.3) | 81.7 (81.7) | 95.7 (95.7) | 66.7 (66.7) |
| L4 two-gesture | 212 | 99.5 (100.0) | – (92.5) | 88.2 (90.6) | 99.5 (100.0) | 88.2 (92.0) |

Target accuracy [%] by information source (469 language-unique / 131 gesture-dependent samples).

| Method | Language-unique | Gesture-dependent |
|---|---:|---:|
| Reasoner | 99.6 | 99.2 |
| Gesture only | 94.2 | 96.9 |
| Language only | 100.0 | 30.5 |
| Rule fusion | 100.0 | 93.1 |
| Reasoner, gestures shuffled | 94.5 | 32.1 |

![levels](dataset_test_many_objects_levels.png)

![actions](dataset_test_many_objects_actions.png)

![examples](dataset_test_many_objects_examples.png)
