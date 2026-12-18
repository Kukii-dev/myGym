Ablation study (dataset_test).

| Variant | Epoch | Target acc. | Reference acc. | Task success | Shuffled, lang.-unique | Shuffled, gesture-dep. |
|---|---:|---:|---:|---:|---:|---:|
| Full reasoner | 10 | 99.7 | 100.0 | 99.7 | 97.7 | 42.7 |
| Without ray prior | 12 | 99.7 | 100.0 | 99.7 | 97.8 | 40.9 |
| Without gesture dropout | 6 | 99.9 | 100.0 | 99.9 | 69.7 | 34.9 |
| Without shared embeddings | 23 | 99.3 | 99.3 | 98.7 | 97.8 | 55.2 |
