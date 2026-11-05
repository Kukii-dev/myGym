# Reasoner: language + gesture integration for manipulation tasks

Input: human pose (one or two pointing gestures), the objects on the table and a
natural-language command. Output: the **target object**, the **reference /
destination object** and the **robot action sequence** (A = approach, G = grasp,
M = move, D = drop, W = withdraw, the myGym `AGMDW` convention).

| File | Role |
|---|---|
| `generate_dataset.py` | Simulates `reach_gesture` episodes in myGym and records poses, objects, instruction and labels across 4 complexity levels |
| `../envs/natural_language.py` (`GestureLanguageGenerator`) | Instruction templates, per-object shapes, left/right from the human's viewpoint |
| `dataset.py` | JSON → tensors, shared word/attribute vocabulary, skeleton graph, pose masks |
| `model.py` | ST-GCN pose encoder with a learned pointing ray, object-set Transformer, language Transformer, cross-attention fusion, 3 heads |
| `train.py` | Weighted 3-head loss, per-level validation metrics, checkpoints |
| `infer.py` | Prints predictions for individual samples |
| `baselines.py` | Gesture-only, language-only and rule-based fusion baselines |
| `evaluate.py` | Model vs. baselines: markdown/JSON tables and figures |

## Complexity levels

| Level | Scene | Gestures | Example |
|---|---|---|---|
| L1 basic | 3 objects, distinct colors | 1 | "pick up this red cube" |
| L2 attributes | 3–4 objects, mixed shapes, shared colors | 1 | "point at the red sphere" (a red cube is also present) |
| L3 relational | 3–5 objects | 1 | "pick up the cube to the left of the green sphere" |
| L4 two-gesture | 4–5 objects | 2 (target, then destination) | "move this red cube to this green pyramid" |

Shapes are sampled per object, so most scenes mix shapes. With probability 0.2,
all objects in a scene share one shape.

## Pipeline

Run from the repository root in the `mygym` conda environment. Run the steps one at a time.

```bash
CFG=myGym/configs/train_gesture_tiago.json

# 1. data: train, test, and a "new task" test with more objects than seen in training
python -m myGym.reasoner.generate_dataset --config $CFG --episodes 6000 --seed 42  --output myGym/reasoner/dataset.json
python -m myGym.reasoner.generate_dataset --config $CFG --episodes 1500 --seed 7   --output myGym/reasoner/dataset_test.json
python -m myGym.reasoner.generate_dataset --config $CFG --episodes 600  --seed 123 --levels 2,3,4 \
       --min_objects 6 --max_objects 7 --output myGym/reasoner/dataset_test_many_objects.json

# 2. training (the best checkpoint is chosen on validation target + reference + action accuracy)
python -m myGym.reasoner.train --data myGym/reasoner/dataset.json \
       --test_data myGym/reasoner/dataset_test.json --save_dir myGym/reasoner_checkpoints

# 2b. (optional) pointing ray learned from scratch instead of the elbow → fingertip init
python -m myGym.reasoner.train --data myGym/reasoner/dataset.json --no_ray_prior \
       --save_dir myGym/reasoner_checkpoints_noprior

# 3. evaluation: tables + figures in myGym/reasoner/results/
python -m myGym.reasoner.evaluate --checkpoint myGym/reasoner_checkpoints/best_reasoner.pt \
       --data myGym/reasoner/dataset_test.json myGym/reasoner/dataset_test_many_objects.json

# 4. inspect individual predictions
python -m myGym.reasoner.infer --checkpoint myGym/reasoner_checkpoints/best_reasoner.pt \
       --data myGym/reasoner/dataset_test.json --split all --n 20
```

## How gestures are used

The GCN computes two attention distributions over the skeleton joints. The
attention-weighted joint positions give the ray's origin and tip, so the
pointing ray is an explicit output of the pose encoder. By default the
attention is initialised at elbow → fingertip and then trained.

Each object is scored by its angle and distance to the ray of every gesture.
Each grounding head selects the gesture that refers to its role (1st gesture →
target, 2nd → destination). A gate computed from the multimodal context can
switch the gesture term off.

`evaluate.py` reports target accuracy separately for *language-unique* samples
(the instruction alone identifies the target) and *gesture-dependent* samples
(e.g. "point at this sphere" with two spheres in the scene).

Training uses **gesture dropout** (`--gesture_dropout 0.3`): 30 % of training
samples receive another sample's gestures with unchanged labels. Without it the
model follows the gesture even when the instruction unambiguously names a
different object. `evaluate.py --shuffle_gestures` measures this by
re-running the model with uninformative gestures.
