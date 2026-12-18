# Thesis analysis

Checkpoint: `myGym/reasoner/checkpoints_ablation/no_ray_prior/best_reasoner.pt` (epoch 12)


## dataset_test (1500 samples)

Hand-defined pointing rays (1860 gestures).

| Ray | Hit rate [%] | Median angle error [°] |
|---|---:|---:|
| r_elbow_base → r_palm | 99.0 | 1.3 |
| r_elbow_base → r_wristz **(used)** | 96.9 | 1.7 |
| r_elbow_base → r_wristx | 94.1 | 2.0 |
| r_shoulder_base → r_wristz | 91.9 | 2.5 |
| r_elbow_base → r_wristy | 91.2 | 2.2 |
| r_elbow_base → endeffector | 90.3 | 3.3 |
| r_forearm → endeffector | 85.6 | 4.7 |
| r_shoulder_base → endeffector | 85.5 | 3.6 |
| r_index0 → endeffector | 78.7 | 10.3 |
| r_index2 → endeffector | 78.5 | 11.1 |
| r_wristz → endeffector | 72.8 | 11.0 |
| r_palm → endeffector | 69.7 | 12.0 |
| head → endeffector | 47.9 | 10.4 |

Learned pointing ray: mean joint attention over 1860 gestures.

| Rank | Origin point | Weight | Tip point | Weight |
|---:|---|---:|---|---:|
| 1 | base | 0.025 | r_index0 | 0.025 |
| 2 | r_shoulder_lift | 0.025 | r_wristx | 0.025 |
| 3 | lwaist | 0.025 | r_wristz | 0.025 |

Learned ray: hit rate 97.9 %, median angle error 2.2° (measured from the tip), median distance origin–tip 0.5 cm.

![ray attention](dataset_test_ray_attention.png)

Task success [%] (target accuracy) / reference accuracy [%].

| Group | n | Reasoner | Gesture only | Language only | Rule fusion | Reasoner, gestures shuffled |
|---|---:|---:|---:|---:|---:|---:|
| Levels L2–L4 | 1118 | 99.6 (99.6) / 100.0 | – (96.2) / 65.1 | 90.3 (90.8) / 98.5 | 98.7 (98.7) / 100.0 | 88.2 (88.4) / 98.7 |
| Point | 383 | 99.0 (99.0) / 100.0 | – (96.6) / 67.6 | 91.1 (91.1) / 100.0 | 97.7 (97.7) / 100.0 | 87.2 (87.2) / 100.0 |
| Pick up | 384 | 100.0 (100.0) / 100.0 | – (98.2) / 66.1 | 89.3 (89.3) / 100.0 | 99.0 (99.0) / 100.0 | 87.8 (87.8) / 100.0 |
| Move (one gesture) | 373 | 100.0 (100.0) / 100.0 | – (96.5) / 66.0 | 88.2 (88.2) / 100.0 | 99.5 (99.5) / 100.0 | 88.2 (88.2) / 100.0 |
| Move to (two gestures) | 360 | 99.7 (99.7) / 100.0 | – (95.6) / 97.5 | 92.2 (93.9) / 95.3 | 100.0 (100.0) / 100.0 | 92.5 (93.1) / 95.8 |
| No second object | 759 | 99.9 (99.9) / 100.0 | – (97.9) / 100.0 | 90.1 (90.1) / 100.0 | 99.9 (99.9) / 100.0 | 90.0 (90.0) / 100.0 |
| Second object as descriptor | 254 | 98.8 (98.8) / 100.0 | – (96.5) / 0.0 | 87.0 (87.0) / 100.0 | 94.9 (94.9) / 100.0 | 78.0 (78.0) / 100.0 |
| Second object as destination | 487 | 99.8 (99.8) / 100.0 | – (95.1) / 72.1 | 92.0 (93.2) / 96.5 | 99.8 (99.8) / 100.0 | 92.8 (93.2) / 96.9 |

Errors of Reasoner: 5 of 1500 samples.

| Type of error | Samples |
|---|---:|
| wrong target | 5 |
| &nbsp;&nbsp;of which hand-defined ray correct | 3 |
| &nbsp;&nbsp;of which reference object chosen as target | 2 |
| &nbsp;&nbsp;of which relation 'left/right of', hand-defined ray correct | 1 |
| &nbsp;&nbsp;of which relation 'left/right of', hand-defined ray wrong | 1 |
| &nbsp;&nbsp;of which relation 'next to', hand-defined ray correct | 1 |
| &nbsp;&nbsp;of which relation 'next to', hand-defined ray wrong | 1 |
| &nbsp;&nbsp;of which relation 'none', hand-defined ray correct | 1 |
| wrong reference | 0 |
| wrong action sequence | 0 |
| more than one part wrong | 0 |
| total | 5 |

| # | Level | Instruction | Target gt→pred | Ref. gt→pred | Actions | Distance gt–pred | Hand-defined ray correct |
|---:|---|---|---|---|---|---:|---|
| 49 | L1 | point at this cube | 0→1 | -1→-1 | ok | 8.5 cm | yes |
| 250 | L3 | point at the cube to the right of the pink cube | 2→3 | 1→1 | ok | 12.6 cm | yes |
| 773 | L3 | point at the cube to the left of the gray cube | 2→3 | 0→0 | ok | 9.1 cm | no |
| 1362 | L3 | point at the pyramid next to the green pyramid | 2→3 | 3→3 | ok | 18.2 cm | yes |
| 1386 | L4 | take this cylinder and put it next to this cylinder | 2→3 | 3→3 | ok | 11.3 cm | no |

Errors of Rule fusion: 15 of 1500 samples.

| Type of error | Samples |
|---|---:|
| wrong target | 15 |
| &nbsp;&nbsp;of which hand-defined ray correct | 11 |
| &nbsp;&nbsp;of which reference object chosen as target | 0 |
| &nbsp;&nbsp;of which relation 'left/right of', hand-defined ray wrong | 3 |
| &nbsp;&nbsp;of which relation 'next to', hand-defined ray correct | 11 |
| &nbsp;&nbsp;of which relation 'none', hand-defined ray wrong | 1 |
| wrong reference | 0 |
| wrong action sequence | 0 |
| more than one part wrong | 0 |
| total | 15 |

| # | Level | Instruction | Target gt→pred | Ref. gt→pred | Actions | Distance gt–pred | Hand-defined ray correct |
|---:|---|---|---|---|---|---:|---|
| 78 | L1 | move this pyramid to the right | 2→1 | -1→-1 | ok | 12.0 cm | no |
| 160 | L3 | point at the cylinder next to the red cylinder | 1→2 | 0→0 | ok | 36.3 cm | yes |
| 296 | L3 | point at the pyramid next to the red pyramid | 1→3 | 0→0 | ok | 61.4 cm | yes |
| 358 | L3 | point at the cylinder next to the pink prism | 4→1 | 2→2 | ok | 27.5 cm | yes |
| 401 | L3 | pick up the sphere next to the blue cylinder | 3→2 | 4→4 | ok | 25.7 cm | yes |
| 500 | L3 | point at the cube to the left of the gray cube | 2→1 | 0→0 | ok | 13.4 cm | no |
| 502 | L3 | point at the cylinder next to the orange pyramid | 2→1 | 3→3 | ok | 65.6 cm | yes |
| 515 | L3 | pick up the cylinder next to the green cube | 1→2 | 0→0 | ok | 42.2 cm | yes |
| 773 | L3 | point at the cube to the left of the gray cube | 2→3 | 0→0 | ok | 9.1 cm | no |
| 869 | L3 | place this prism to the right of the cyan sphere | 0→3 | 2→2 | ok | 11.0 cm | no |
| 957 | L3 | point at the prism next to the pink prism | 3→0 | 2→2 | ok | 14.4 cm | yes |
| 991 | L3 | point at the cylinder next to the cyan cylinder | 3→4 | 2→2 | ok | 37.5 cm | yes |
| 1191 | L3 | pick up the sphere next to the pink sphere | 0→3 | 1→1 | ok | 22.8 cm | yes |
| 1311 | L3 | pick up the sphere next to the blue sphere | 2→3 | 1→1 | ok | 46.5 cm | yes |
| 1362 | L3 | point at the pyramid next to the green pyramid | 2→4 | 3→3 | ok | 21.3 cm | yes |

