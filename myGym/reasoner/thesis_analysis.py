"""
Analyses for the Evaluation chapter of the thesis (not needed for normal use).

    # everything for the two test sets
    python -m myGym.reasoner.thesis_analysis \\
        --checkpoint myGym/reasoner_checkpoints/best_reasoner.pt \\
        --data myGym/reasoner/dataset_test.json myGym/reasoner/dataset_test_many_objects.json \\
        --timing --out_dir myGym/reasoner/results

    # only the comparison of the hand-defined rays (no trained model needed)
    python -m myGym.reasoner.thesis_analysis --data myGym/reasoner/dataset.json \\
        --out_dir myGym/reasoner/results_rays

    # ablation table from the evaluate.py --shuffle_gestures results of the variants
    python -m myGym.reasoner.thesis_analysis --out_dir myGym/reasoner/results_ablation --ablation \\
        "Full reasoner=myGym/reasoner/results/results.json" \\
        "Without ray prior=myGym/reasoner/results_ablation/no_ray_prior/results.json" ...

Writes thesis_analysis.md (and <dataset>_ray_attention.png) to --out_dir. For every dataset:
  - hit rate and median angle error of pointing rays defined by fixed pairs of joints
With --checkpoint, in addition:
  - mean joint attention of the learned ray (table + figure), its hit rate and angle error
    (measured from the ray tip) and the distance between its origin and tip
  - task success / target / reference accuracy over L2–L4 together, per command type and
    per role of the second object (reasoner, language only, rule fusion, shuffled gestures)
  - errors of the reasoner and of the rule-based fusion, by type and one by one
With --timing: inference time per sample for batch size 1 and 128.
With --ablation: the ablation table (written to ablation.md).
"""

import argparse
import json
import math
import os
import re
import time
from collections import Counter
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from myGym.reasoner.baselines import RAY_FROM_JOINT, RAY_TO_JOINT, _frames, ray_distances, run_baseline
from myGym.reasoner.dataset import collate_fn, load_dataset_file
from myGym.reasoner.evaluate import (METHOD_LABELS, SERIES, SURFACE, TEXT, TEXT_2, _fmt,
                                     _gesture_shuffling_collate, _style_axes)
from myGym.reasoner.infer import build_model_from_ckpt, load_checkpoint, load_eval_dataset
from myGym.reasoner.train import hardware_info, predict_loader, summarize

# Joint pairs of the hand-defined rays
RAY_CANDIDATES = [
    ("r_elbow_base", "r_wristz"), ("r_elbow_base", "r_wristx"), ("r_elbow_base", "r_wristy"),
    ("r_elbow_base", "r_palm"), ("r_elbow_base", "endeffector"), ("r_forearm", "endeffector"),
    ("r_shoulder_base", "r_wristz"), ("r_shoulder_base", "endeffector"),
    ("r_wristz", "endeffector"), ("r_index0", "endeffector"), ("r_index2", "endeffector"),
    ("r_palm", "endeffector"), ("head", "endeffector"),
]
COMMANDS = {"point": "Point", "pick_up": "Pick up", "move": "Move (one gesture)",
            "move_to": "Move to (two gestures)"}
ROLES = {None: "No second object", "descriptor": "Second object as descriptor",
         "destination": "Second object as destination"}
GROUP_METHODS = ["reasoner", "gesture_only", "language_only", "rule_fusion", "reasoner_shuffled"]


# ---------------------------------------------------------------------------
# Pointing rays
# ---------------------------------------------------------------------------

def _angle_deg(v: np.ndarray, d: np.ndarray) -> float:
    cos = v @ d / (np.linalg.norm(v) * np.linalg.norm(d) + 1e-12)
    return math.degrees(math.acos(np.clip(cos, -1.0, 1.0)))


def hand_rays(samples, joint_names) -> str:
    """
    Hit rate (the nearest object to the ray is the pointed-at one, objects behind the arm
    ignored) and median angle error (between the ray and the line from its origin to the
    pointed-at object) of each joint pair; gesture 1 → target, gesture 2 → destination.
    """
    rows = []
    for a, b in RAY_CANDIDATES:
        if not joint_names or a not in joint_names or b not in joint_names:
            continue
        i, j = joint_names.index(a), joint_names.index(b)
        hits, angles = 0, []
        for s in samples:
            pos = np.array([o["position"] for o in s["objects"]])
            for frame, gt in zip(_frames(s), [s["target_object_idx"], s.get("reference_object_idx", -1)]):
                if gt >= 0:
                    hits += int(np.argmin(ray_distances(frame, pos, i, j)) == gt)
                    p0 = np.asarray(frame[i])
                    angles.append(_angle_deg(pos[gt] - p0, np.asarray(frame[j]) - p0))
        rows.append((hits / len(angles), float(np.median(angles)), f"{a} → {b}"
                     f"{' **(used)**' if (a, b) == (RAY_FROM_JOINT, RAY_TO_JOINT) else ''}", len(angles)))
    if not rows:
        return "Hand-defined rays: no joint names in the dataset meta."
    rows.sort(key=lambda r: -r[0])
    return "\n".join([f"Hand-defined pointing rays ({rows[0][3]} gestures).", "",
                      "| Ray | Hit rate [%] | Median angle error [°] |", "|---|---:|---:|"] +
                     [f"| {name} | {_fmt(acc)} | {ang:.1f} |" for acc, ang, name, _ in rows])


@torch.no_grad()
def learned_ray(model, loader, samples, joint_names, png: str = None, top: int = 3) -> str:
    """Mean joint attention of the learned ray, its hit rate, angle error and origin–tip distance."""
    sum_o = sum_t = 0
    hits, angles, spans = 0, [], []
    for batch in loader:
        pose, mask = batch["pose"], batch["pose_mask"]
        _, _, _, rays = model.pose_encoder.encode(pose, mask, return_rays=True)
        a_o, a_t = model.pose_encoder.ray_attention(pose)
        sum_o = sum_o + a_o[~mask].sum(0)
        sum_t = sum_t + a_t[~mask].sum(0)
        span = torch.einsum("btk,btkc->btc", a_t - a_o, pose[..., :3]).norm(dim=-1)
        for b, idx in enumerate(batch["index"].tolist()):
            s = samples[idx]
            pos = np.array([o["position"] for o in s["objects"]])
            gts = [s["target_object_idx"], s.get("reference_object_idx", -1)]
            for t in range(min(pose.size(1), 2)):
                if mask[b, t] or gts[t] < 0:
                    continue
                tip, d = rays["tip"][b, t].numpy(), rays["dir"][b, t].numpy()
                d = d / (np.linalg.norm(d) + 1e-12)
                rel = pos - tip
                along = rel @ d
                perp = np.linalg.norm(rel - along[:, None] * d, axis=1)
                perp[along < 0] = np.inf                        # objects behind the tip
                hits += int(np.argmin(perp) == gts[t])
                angles.append(_angle_deg(rel[gts[t]], d))
                spans.append(float(span[b, t]))
    n = len(angles)
    origin, tip = (sum_o / n).numpy(), (sum_t / n).numpy()
    names = joint_names or [str(k) for k in range(len(origin))]
    lines = [f"Learned pointing ray: mean joint attention over {n} gestures.", "",
             "| Rank | Origin point | Weight | Tip point | Weight |", "|---:|---|---:|---|---:|"]
    for k, (i, j) in enumerate(zip(np.argsort(origin)[::-1][:top], np.argsort(tip)[::-1][:top]), 1):
        lines.append(f"| {k} | {names[i]} | {origin[i]:.3f} | {names[j]} | {tip[j]:.3f} |")
    lines += ["", f"Learned ray: hit rate {100 * hits / n:.1f} %, median angle error "
                  f"{np.median(angles):.1f}° (measured from the tip), median distance origin–tip "
                  f"{100 * np.median(spans):.1f} cm."]
    if png:
        _plot_attention(origin, tip, names, png)
        lines += ["", f"![ray attention]({os.path.basename(png)})"]
    return "\n".join(lines)


def _plot_attention(origin, tip, names, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), facecolor=SURFACE, sharex=True)
    for ax, w, label, color in ((axes[0], origin, "Ray origin", SERIES["reasoner"]),
                                (axes[1], tip, "Ray tip", SERIES["gesture_only"])):
        _style_axes(ax)
        ax.bar(x, w, 0.75, color=color)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Mean weight", color=TEXT_2)
        ax.set_title(label, fontsize=11, color=TEXT, loc="left")
    axes[1].set_xticks(x, names, rotation=90, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Results by group, errors, timing
# ---------------------------------------------------------------------------

def group_table(records: Dict[str, List[Dict]], samples, N: int) -> str:
    """Task success (target acc.) / reference acc. for L2–L4, per command type and per role."""
    methods = [m for m in GROUP_METHODS if m in records]
    groups = [("Levels L2–L4", lambda s: s.get("complexity", 0) >= 2)]
    groups += [(name, lambda s, k=k: s.get("action_type") == k) for k, name in COMMANDS.items()]
    groups += [(name, lambda s, k=k: s.get("ref_role") == k) for k, name in ROLES.items()]
    rows = ["Task success [%] (target accuracy) / reference accuracy [%].", "",
            "| Group | n | " + " | ".join(METHOD_LABELS[m] for m in methods) + " |",
            "|---|---:|" + "---:|" * len(methods)]
    for name, keep in groups:
        idx = {i for i, s in enumerate(samples) if keep(s)}
        if not idx:
            continue
        cells = []
        for m in methods:
            x = summarize([r for r in records[m] if r["index"] in idx], N)
            cells.append(f"{_fmt(x['task_success'])} ({_fmt(x['obj_accuracy'])}) / {_fmt(x['ref_accuracy'])}")
        rows.append(f"| {name} | {len(idx)} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _relation(instruction: str) -> str:
    text = f" {instruction.lower()} "
    if " next to " in text:
        return "next to"
    if " left of " in text or " right of " in text:
        return "left/right of"
    return "none"


def error_table(records: Dict[str, List[Dict]], samples, method: str) -> str:
    """Wrongly solved samples of one method by type, and the list of all of them."""
    gest = {r["index"]: r for r in records["gesture_only"]}
    c, lines = Counter(), []
    for r in records[method]:
        s = samples[r["index"]]
        t_ok, r_ok = r["target_pred"] == r["target_gt"], r["ref_pred"] == r["ref_gt"]
        a_ok = r["action_pred"] is None or r["action_pred"] == r["action_gt"]
        if t_ok and r_ok and a_ok:
            continue
        g = gest[r["index"]]                    # hand-defined ray of the gesture whose object is wrong
        ray_ok = g["target_pred"] == r["target_gt"] if not t_ok else g["ref_pred"] == r["ref_gt"]
        c["total"] += 1
        if not t_ok and r_ok and a_ok:
            c["wrong target"] += 1
            c["  reference object chosen as target"] += int(r["target_pred"] == r["ref_gt"])
            c["  hand-defined ray correct"] += int(ray_ok)
            c[f"  relation '{_relation(s['instruction'])}', hand-defined ray "
              f"{'correct' if ray_ok else 'wrong'}"] += 1
        elif t_ok and not r_ok and a_ok:
            c["wrong reference"] += 1
        elif t_ok and r_ok:
            c["wrong action sequence"] += 1
        else:
            c["more than one part wrong"] += 1
        pos = np.array([o["position"] for o in s["objects"]])
        gt, pr = (r["target_gt"], r["target_pred"]) if not t_ok else (r["ref_gt"], r["ref_pred"])
        dist = f"{100 * np.linalg.norm(pos[gt][:2] - pos[pr][:2]):.1f} cm" if min(gt, pr) >= 0 else "–"
        lines.append(f"| {r['index']} | L{s.get('complexity', '?')} | {s['instruction']} | "
                     f"{r['target_gt']}→{r['target_pred']} | {r['ref_gt']}→{r['ref_pred']} | "
                     f"{'ok' if a_ok else 'wrong'} | {dist} | {'yes' if ray_ok else 'no'} |")
    order = ["wrong target"] + sorted(k for k in c if k.startswith("  ")) + \
            ["wrong reference", "wrong action sequence", "more than one part wrong", "total"]
    out = [f"Errors of {METHOD_LABELS[method]}: {c['total']} of {len(records[method])} samples.", "",
           "| Type of error | Samples |", "|---|---:|"]
    out += [f"| {k.replace('  ', '&nbsp;&nbsp;of which ')} | {c[k]} |" for k in order]
    if lines:
        out += ["", "| # | Level | Instruction | Target gt→pred | Ref. gt→pred | Actions | "
                    "Distance gt–pred | Hand-defined ray correct |",
                "|---:|---|---|---|---|---|---:|---|"] + lines
    return "\n".join(out)


@torch.no_grad()
def inference_time(model, ds, action_vocab) -> Dict[int, float]:
    """Median time per sample [ms] over 200 single samples and over 8 batches of 128, incl. decoding."""
    out = {}
    for bs, n_batches in ((1, 200), (128, 8)):
        loader = DataLoader(ds, batch_size=bs, collate_fn=collate_fn)
        per_sample = []
        for k, b in zip(range(n_batches + 3), loader):
            t0 = time.perf_counter()
            model.predict(pose=b["pose"], objects=b["objects"], obj_cat=b["obj_cat"],
                          lang_tokens=b["lang_tokens"], obj_mask=b["obj_mask"], lang_mask=b["lang_mask"],
                          pose_mask=b["pose_mask"], start_token_id=action_vocab.start_id,
                          end_token_id=action_vocab.end_id)
            if k >= 3:                                          # first 3 batches are warm-up
                per_sample.append((time.perf_counter() - t0) / b["pose"].size(0))
        out[bs] = 1000 * float(np.median(per_sample))
    return out


def ablation_table(variants: List[str], dataset: str) -> str:
    """
    One row per "Label=path/to/results.json" (evaluate.py --shuffle_gestures output): selected
    epoch, target / reference accuracy, task success, and the target accuracy with shuffled
    gestures on the language-unique and gesture-dependent samples.
    """
    rows = ["| Variant | Epoch | Target acc. | Reference acc. | Task success | "
            "Shuffled, lang.-unique | Shuffled, gesture-dep. |", "|---|---:|---:|---:|---:|---:|---:|"]
    for v in variants:
        label, path = v.split("=", 1)
        res = json.load(open(path))[dataset]
        o = res["reasoner"]["overall"]
        vals = [o["obj_accuracy"], o["ref_accuracy"], o["task_success"]]
        shuf = res.get("reasoner_shuffled", {})
        if shuf.get("gesture_dependent"):
            all_, gd = shuf["overall"], shuf["gesture_dependent"]
            # language-unique = all samples minus the gesture-dependent ones
            vals += [(all_["obj_accuracy"] * all_["n"] - gd["obj_accuracy"] * gd["n"]) / (all_["n"] - gd["n"]),
                     gd["obj_accuracy"]]
        else:
            vals += [float("nan")] * 2
        md_path = os.path.join(os.path.dirname(path), "results.md")       # header holds the epoch
        m = re.search(r"\(epoch (\d+)\)", open(md_path).read()) if os.path.exists(md_path) else None
        ep = m.group(1) if m else "?"
        rows.append(f"| {label} | {ep} | " + " | ".join(f"{100 * x:.1f}" for x in vals) + " |")
    return "\n".join([f"Ablation study ({dataset}).", ""] + rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None, help="Without it, only the hand-defined rays")
    p.add_argument("--data", nargs="+", default=[])
    p.add_argument("--out_dir", default="myGym/reasoner/results")
    p.add_argument("--timing", action="store_true", help="Also measure the inference time")
    p.add_argument("--no_plots", action="store_true")
    p.add_argument("--ablation", nargs="+", default=None, metavar="LABEL=RESULTS_JSON",
                   help="Collect the ablation table from evaluate.py results of the variants")
    p.add_argument("--ablation_dataset", default="dataset_test")
    args = p.parse_args()
    if not args.data and not args.ablation:
        p.error("give --data and/or --ablation")

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cpu")
    md = ["# Thesis analysis\n"]
    model = None
    if args.checkpoint:
        ckpt = load_checkpoint(args.checkpoint)
        model, lang_vocab, action_vocab, cfg = build_model_from_ckpt(ckpt, device)
        model.eval()
        md.append(f"Checkpoint: `{args.checkpoint}` (epoch {ckpt.get('epoch', '?')})\n")

    for path in args.data:
        name = os.path.splitext(os.path.basename(path))[0]
        samples, meta = load_dataset_file(path)
        md += [f"\n## {name} ({len(samples)} samples)\n", hand_rays(samples, meta.get("joint_names")), ""]
        if model is None:
            continue

        ds = load_eval_dataset(path, lang_vocab, action_vocab, cfg)
        S = ds.raw_data
        loader = DataLoader(ds, batch_size=128, collate_fn=collate_fn)
        png = None if args.no_plots else os.path.join(args.out_dir, f"{name}_ray_attention.png")
        md += [learned_ray(model, loader, S, ds.joint_names, png), ""]

        records = {"reasoner": predict_loader(model, loader, device, action_vocab)}
        for b in ("gesture_only", "language_only", "rule_fusion"):
            records[b] = run_baseline(b, S, ds.joint_names)
        shuf = DataLoader(ds, batch_size=128, collate_fn=_gesture_shuffling_collate(seed=0))
        records["reasoner_shuffled"] = predict_loader(model, shuf, device, action_vocab)
        md += [group_table(records, S, cfg["max_objects"]), "",
               error_table(records, S, "reasoner"), "", error_table(records, S, "rule_fusion"), ""]

    if args.timing and model is not None:
        ds = load_eval_dataset(args.data[0], lang_vocab, action_vocab, cfg)
        t, hw = inference_time(model, ds, action_vocab), hardware_info(device)
        md += [f"\n## Inference time ({hw['cpu']}, {hw['cpu_threads']} threads)\n",
               f"{t[1]:.2f} ms per sample with batch size 1, {t[128]:.3f} ms with batch size 128 "
               f"(median, incl. the generation of the action sequence)."]

    outputs = []
    if args.data:
        outputs.append(("thesis_analysis.md", "\n".join(md)))
    if args.ablation:
        outputs.append(("ablation.md", ablation_table(args.ablation, args.ablation_dataset)))
    for fname, text in outputs:
        print(text)
        with open(os.path.join(args.out_dir, fname), "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
