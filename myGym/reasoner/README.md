# Reasoner: language + gesture integration for manipulation tasks

Input: a natural-language command, one or two pointing gestures (human pose) and the
objects on the table. Output: the **target object**, the **reference / destination
object** and the **robot action sequence** (A = approach, G = grasp, M = move,
D = drop, W = withdraw).

| File | Role |
|---|---|
| `generate_dataset.py` | Simulates `reach_gesture` episodes in myGym and records poses, objects, commands and labels |
| `../envs/natural_language.py` | Command templates and spatial relations |
| `dataset.py` | JSON → tensors, shared word/attribute vocabulary, skeleton graph |
| `model.py` | Pose encoder with a learned pointing ray, object and language Transformers, cross-attention fusion, 3 heads |
| `train.py` | Training with gesture dropout; saves checkpoints and `history.json` |
| `evaluate.py` | Model vs. baselines: tables (markdown/JSON) and figures |
| `infer.py` | Prints the predictions for individual samples |
| `baselines.py` | Gesture-only, language-only and rule-based fusion baselines |
| `thesis_analysis.py` | Additional analyses for the thesis, not needed for normal use |

The dataset has four complexity levels: L1 basic commands, L2 shared colors,
L3 spatial relations ("the cube to the left of the green sphere") and L4 two gestures
(target, then destination).

## Usage

Run from the repository root in the `mygym` conda environment, one step at a time.

```bash
# 1. data: training set, test set, test set with more objects than in training
CFG=myGym/configs/train_gesture_tiago.json
python -m myGym.reasoner.generate_dataset --config $CFG --episodes 6000 --seed 42  --output myGym/reasoner/dataset.json
python -m myGym.reasoner.generate_dataset --config $CFG --episodes 1500 --seed 7   --output myGym/reasoner/dataset_test.json
python -m myGym.reasoner.generate_dataset --config $CFG --episodes 600  --seed 123 --levels 2,3,4 \
       --min_objects 6 --max_objects 7 --output myGym/reasoner/dataset_test_many_objects.json

# 2. training → best_reasoner.pt, final_reasoner.pt, history.json
python -m myGym.reasoner.train --data myGym/reasoner/dataset.json \
       --test_data myGym/reasoner/dataset_test.json --save_dir myGym/reasoner/checkpoints

# 3. evaluation → myGym/reasoner/results/ (results.md, results.json, figures)
python -m myGym.reasoner.evaluate --checkpoint myGym/reasoner/checkpoints/best_reasoner.pt \
       --data myGym/reasoner/dataset_test.json myGym/reasoner/dataset_test_many_objects.json \
       --shuffle_gestures

# 4. individual predictions
python -m myGym.reasoner.infer --checkpoint myGym/reasoner/checkpoints/best_reasoner.pt \
       --data myGym/reasoner/dataset_test.json --split all --n 20
```

`evaluate.py` reports the target, reference and action metrics and the task success of
the model and the baselines, overall and per level. Target accuracy is also reported
separately for *language-unique* samples (the command alone identifies the target) and
*gesture-dependent* samples. `--shuffle_gestures` adds a run in which every sample gets
another sample's gestures, which shows whether the model follows a gesture that
contradicts the command.

Training options:
- `--gesture_dropout 0.3` (default): 30 % of training samples get another sample's
  gestures, so the model learns not to follow a gesture blindly.
- `--no_ray_prior`: the pointing ray is learned from uniform joint attention instead of
  starting at elbow → wrist.

## Thesis analysis

The checkpoints of the thesis are in `myGym/reasoner/checkpoints*/` and the outputs in
`myGym/reasoner/results*/`, so steps 3 and 4 and the commands below run without training.

```bash
# hand-defined pointing rays on the training set (no model needed) → results_rays/thesis_analysis.md
python -m myGym.reasoner.thesis_analysis --data myGym/reasoner/dataset.json --out_dir myGym/reasoner/results_rays

# pointing rays, command types, list of errors, inference time → results/thesis_analysis.md
python -m myGym.reasoner.thesis_analysis --checkpoint myGym/reasoner/checkpoints/best_reasoner.pt \
       --data myGym/reasoner/dataset_test.json myGym/reasoner/dataset_test_many_objects.json \
       --timing --out_dir myGym/reasoner/results

# ablation table → results_ablation/ablation.md. Each variant is trained with one of
# --no_ray_prior / --gesture_dropout 0 / --cat_embed_dim 64 (--save_dir checkpoints_ablation/<variant>)
# and evaluated with evaluate.py --shuffle_gestures --out_dir results_ablation/<variant>
python -m myGym.reasoner.thesis_analysis --out_dir myGym/reasoner/results_ablation --ablation \
       "Full reasoner=myGym/reasoner/results/results.json" \
       "Without ray prior=myGym/reasoner/results_ablation/no_ray_prior/results.json" \
       "Without gesture dropout=myGym/reasoner/results_ablation/no_dropout/results.json" \
       "Without shared embeddings=myGym/reasoner/results_ablation/no_shared/results.json"
```
