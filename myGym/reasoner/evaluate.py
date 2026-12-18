"""
Evaluation of a trained Reasoner against the rule-based baselines.

Usage:
    python -m myGym.reasoner.evaluate \\
        --checkpoint myGym/reasoner_checkpoints/best_reasoner.pt \\
        --data myGym/reasoner/dataset_test.json myGym/reasoner/dataset_test_many_objects.json \\
        --out_dir myGym/reasoner/results

Writes to --out_dir:
    results.md                 overall + per-complexity-level tables (markdown)
    results.json               all metrics (machine readable)
    <dataset>_levels.png       target / reference accuracy per level, model vs. baselines
    <dataset>_actions.png      action-sequence confusion matrix of the model
    <dataset>_examples.png     top-down scenes with gestures, ground truth and predictions
"""

import argparse
import json
import math
import os
from collections import Counter
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from myGym.reasoner.baselines import BASELINES, ray_indices, run_baseline
from myGym.reasoner.dataset import collate_fn
from myGym.reasoner.infer import build_model_from_ckpt, load_checkpoint, load_eval_dataset
from myGym.reasoner.train import predict_loader, summarize, summarize_by

METHOD_LABELS = {
    "reasoner": "Reasoner",
    "gesture_only": "Gesture only",
    "language_only": "Language only",
    "rule_fusion": "Rule fusion",
    "reasoner_shuffled": "Reasoner, gestures shuffled",
}
LEVEL_NAMES = {0: "legacy", 1: "L1 basic", 2: "L2 attributes", 3: "L3 relational", 4: "L4 two-gesture"}

# Figure palette
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"reasoner": "#2a78d6", "gesture_only": "#eb6834",
          "language_only": "#1baf7a", "rule_fusion": "#eda100",
          "reasoner_shuffled": "#e87ba4"}
SEQ_CMAP = ["#fcfcfb", "#cfe0f6", "#9cc1ee", "#5f9be3", "#2a78d6", "#1b5aa8", "#103d75"]

# Literal object colours for scene drawings
OBJ_COLORS = {"red": "#d93b3b", "green": "#2e9e3e", "blue": "#2f62d6", "cyan": "#22b8c8",
              "orange": "#f08a24", "pink": "#e77fb3", "gray": "#8a8a8a"}
OBJ_MARKERS = {"cube": "s", "sphere": "o", "cylinder": "h", "prism": "^", "pyramid": "v"}


def _fmt(v, pct=True):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{100 * v:.1f}" if pct else f"{v:.2f}"


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def overall_table(results: Dict[str, Dict]) -> str:
    rows = ["| Method | Target acc. [%] | Target F1 [%] | Reference acc. [%] | "
            "Action exact [%] | Levenshtein ↓ | Task success [%] |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for m, r in results.items():
        o = r["overall"]
        rows.append(f"| {METHOD_LABELS[m]} | {_fmt(o['obj_accuracy'])} | {_fmt(o['obj_f1'])} | "
                    f"{_fmt(o['ref_accuracy'])} | {_fmt(o['action_exact'])} | "
                    f"{_fmt(o['action_levenshtein'], pct=False)} | {_fmt(o['task_success'])} |")
    return "\n".join(rows)


def gesture_dependence(samples, joint_names, n_seeds: int = 8) -> List[bool]:
    """
    True for samples whose target the instruction alone does not identify
    (language-only is wrong for at least one random tie-break).
    """
    runs = [run_baseline("language_only", samples, joint_names, seed=k) for k in range(n_seeds)]
    return [not all(r[i]["target_pred"] == r[i]["target_gt"] for r in runs)
            for i in range(len(samples))]


def gesture_table(records: Dict[str, List[Dict]], needs_gesture: List[bool]) -> str:
    n_g = sum(needs_gesture)
    rows = [f"Target accuracy [%] by information source "
            f"({len(needs_gesture) - n_g} language-unique / {n_g} gesture-dependent samples).", "",
            "| Method | Language-unique | Gesture-dependent |", "|---|---:|---:|"]
    for m, recs in records.items():
        cells = []
        for flag in (False, True):
            sub = [r for r in recs if needs_gesture[r["index"]] == flag]
            acc = sum(r["target_pred"] == r["target_gt"] for r in sub) / len(sub) if sub else float("nan")
            cells.append(_fmt(acc))
        rows.append(f"| {METHOD_LABELS[m]} | {cells[0]} | {cells[1]} |")
    return "\n".join(rows)


def level_table(results: Dict[str, Dict]) -> str:
    levels = sorted({lv for r in results.values() for lv in r["by_level"]})
    head = "| Level | n | " + " | ".join(METHOD_LABELS[m] for m in results) + " |"
    rows = ["Task success (target + reference + actions all correct) [%]; "
            "target accuracy in brackets.", "", head,
            "|---|---:|" + "---:|" * len(results)]
    for lv in levels:
        n = next(iter(results.values()))["by_level"][lv]["n"]
        cells = []
        for r in results.values():
            m = r["by_level"].get(lv, {})
            cells.append(f"{_fmt(m.get('task_success'))} ({_fmt(m.get('obj_accuracy'))})")
        rows.append(f"| {LEVEL_NAMES.get(lv, lv)} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_levels(results: Dict[str, Dict], path: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = sorted({lv for r in results.values() for lv in r["by_level"]})
    methods = list(results)
    metrics = [("obj_accuracy", "Target object accuracy"), ("ref_accuracy", "Reference object accuracy")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE, sharey=True)
    width = 0.8 / len(methods)
    x = np.arange(len(levels))
    for ax, (key, label) in zip(axes, metrics):
        _style_axes(ax)
        for k, m in enumerate(methods):
            vals = [results[m]["by_level"].get(lv, {}).get(key, np.nan) for lv in levels]
            bars = ax.bar(x + (k - (len(methods) - 1) / 2) * width, vals, width * 0.88,
                          color=SERIES[m], label=METHOD_LABELS[m], edgecolor=SURFACE, linewidth=1)
            if m == "reasoner":   # value labels on our model only
                for b, v in zip(bars, vals):
                    if not np.isnan(v):
                        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{100 * v:.0f}",
                                ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x, [LEVEL_NAMES.get(lv, str(lv)) for lv in levels])
        ax.set_ylim(0, 1.08)
        ax.set_title(label, fontsize=11, color=TEXT, loc="left")
    axes[0].set_ylabel("Accuracy", color=TEXT_2)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(methods), frameon=False,
               fontsize=9, labelcolor=TEXT, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, fontsize=12, color=TEXT, x=0.01, ha="left", y=1.06)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_action_confusion(records: List[Dict], path: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    seq = lambda a: "".join(a) if a else "∅"
    labels = sorted({seq(r["action_gt"]) for r in records} | {seq(r["action_pred"]) for r in records},
                    key=lambda s: (len(s), s))
    idx = {l: i for i, l in enumerate(labels)}
    M = np.zeros((len(labels), len(labels)))
    for r in records:
        M[idx[seq(r["action_gt"])], idx[seq(r["action_pred"])]] += 1
    row = M.sum(1, keepdims=True)
    P = np.divide(M, row, out=np.zeros_like(M), where=row > 0)

    fig, ax = plt.subplots(figsize=(1.1 * len(labels) + 2, 1.0 * len(labels) + 1.5), facecolor=SURFACE)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_CMAP)
    im = ax.imshow(P, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if M[i, j] > 0:
                ax.text(j, i, f"{100 * P[i, j]:.0f}%\n({int(M[i, j])})", ha="center", va="center",
                        fontsize=8, color="#ffffff" if P[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted sequence", color=TEXT_2)
    ax.set_ylabel("Ground-truth sequence", color=TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8)
    cb.outline.set_visible(False)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_examples(samples, records, joint_names, path: str, n: int = 6, seed: int = 0):
    """Top-down (x-y) view of n scenes: objects, pointing rays, ground truth and prediction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import textwrap

    rng = np.random.default_rng(seed)
    by_level = {}
    for r in records:
        by_level.setdefault(r["complexity"], []).append(r)
    picks = []
    for lv in sorted(by_level):            # spread the examples over the levels
        k = max(1, n // max(len(by_level), 1))
        picks += list(rng.choice(by_level[lv], size=min(k, len(by_level[lv])), replace=False))
    picks = picks[:n]
    i_from, i_to = ray_indices(joint_names)

    # drawn at its final size (about one page width), so the text stays readable when printed
    cols = 2 if len(picks) <= 4 else 3
    rows = math.ceil(len(picks) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.3 * rows), facecolor=SURFACE)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(picks):]:
        ax.axis("off")

    for ax, r in zip(axes, picks):
        s = samples[r["index"]]
        _style_axes(ax)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        pos = np.array([o["position"] for o in s["objects"]])
        frames = s["poses"] if "poses" in s else [s["pose"]]
        # Human's view: horizontal = −y (human's left is left), vertical = x
        H = lambda p: (-p[..., 1], p[..., 0])
        for f_i, (frame, ls) in enumerate(zip(frames, ["-", "--"])):
            p0, p1 = np.array(frame[i_from]), np.array(frame[i_to])
            d = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-9)
            end = p1 + d * 1.2
            hx, hy = H(np.stack([p1, end]))
            ax.plot(hx, hy, ls, color=TEXT_2, linewidth=1.2, zorder=1,
                    label=f"gesture {f_i + 1}")
        for j, o in enumerate(s["objects"]):
            hx, hy = H(pos[j])
            ax.scatter(hx, hy, s=80, marker=OBJ_MARKERS.get(o["shape"], "o"),
                       color=OBJ_COLORS.get(o["color"], "#777"), edgecolor=SURFACE,
                       linewidth=1, zorder=3)
        tx, ty = H(pos[r["target_gt"]])
        ax.scatter(tx, ty, s=260, facecolor="none", edgecolor=TEXT, linewidth=1.2, zorder=4,
                   label="target (gt)")
        if r["ref_gt"] >= 0:
            rx, ry = H(pos[r["ref_gt"]])
            ax.scatter(rx, ry, s=260, facecolor="none", edgecolor=TEXT, linewidth=1.0,
                       linestyle=":", zorder=4, label="reference (gt)")
        px, py = H(pos[r["target_pred"]])
        ax.scatter(px, py, s=50, marker="x", color=TEXT, linewidth=1.5, zorder=5,
                   label="target (pred)")
        ok = (r["target_pred"] == r["target_gt"] and r["ref_pred"] == r["ref_gt"]
              and r["action_pred"] == r["action_gt"])
        xs, ys = H(pos)                     # same square extent in every panel
        half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 0.12
        cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("← human's left    human's right →", fontsize=7, color=TEXT_2)
        wrapped = "\n".join(textwrap.wrap(f"\"{s['instruction']}\"", 42))
        ax.set_title(f"{LEVEL_NAMES.get(r['complexity'], '')} · {'correct' if ok else 'error'}\n"
                     f"{wrapped}\npredicted actions: {''.join(r['action_pred']) or '–'}",
                     fontsize=8, color=TEXT, loc="left")
    uniq = {}
    for ax in axes[:len(picks)]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            uniq.setdefault(l, h)
    order = ["gesture 1", "gesture 2", "target (gt)", "reference (gt)", "target (pred)"]
    uniq = {l: uniq[l] for l in order if l in uniq}
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=len(uniq), frameon=False,
               fontsize=8, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _gesture_shuffling_collate(seed: int = 0):
    """collate_fn that gives every sample the gesture frames of another sample in the batch."""
    gen = torch.Generator().manual_seed(seed)

    def collate(batch):
        out = collate_fn(batch)
        B = out["pose"].size(0)
        perm = torch.randperm(B, generator=gen)
        if B > 1:                       # no sample keeps its own gestures
            fixed = perm == torch.arange(B)
            perm[fixed] = (perm[fixed] + 1) % B
        out["pose"], out["pose_mask"] = out["pose"][perm], out["pose_mask"][perm]
        return out
    return collate


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", nargs="+", required=True, help="One or more evaluation datasets")
    parser.add_argument("--out_dir", default="myGym/reasoner/results")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--no_plots", action="store_true")
    parser.add_argument("--shuffle_gestures", action="store_true",
                        help="Ablation: also evaluate with every sample's gestures replaced by "
                             "those of another sample")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.checkpoint)
    model, lang_vocab, action_vocab, cfg = build_model_from_ckpt(ckpt, device)
    os.makedirs(args.out_dir, exist_ok=True)

    md = [f"# Reasoner evaluation\n", f"Checkpoint: `{args.checkpoint}` (epoch {ckpt.get('epoch', '?')})\n"]
    all_results = {}
    for path in args.data:
        name = os.path.splitext(os.path.basename(path))[0]
        ds = load_eval_dataset(path, lang_vocab, action_vocab, cfg)
        n_unk = sum(t == lang_vocab.token2id[lang_vocab.UNK]
                    for s in ds.raw_data for t in lang_vocab.encode(s["instruction"].lower().split()))
        loader = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate_fn)

        records = {"reasoner": predict_loader(model, loader, device, action_vocab)}
        for b in BASELINES:
            records[b] = run_baseline(b, ds.raw_data, ds.joint_names)
        if args.shuffle_gestures:
            shuf_loader = DataLoader(ds, batch_size=args.batch_size,
                                     collate_fn=_gesture_shuffling_collate(seed=0))
            records["reasoner_shuffled"] = predict_loader(model, shuf_loader, device, action_vocab)

        results = {m: {"overall": summarize(r, cfg["max_objects"]),
                       "by_level": summarize_by(r, "complexity", cfg["max_objects"])}
                   for m, r in records.items()}
        all_results[name] = results

        n_obj = Counter(len(s["objects"]) for s in ds.raw_data)
        needs_gesture = gesture_dependence(ds.raw_data, ds.joint_names)
        g_table = gesture_table(records, needs_gesture)
        for m in results:
            sub = [r for r in records[m] if needs_gesture[r["index"]]]
            results[m]["gesture_dependent"] = summarize(sub, cfg["max_objects"]) if sub else {}

        md += [f"\n## {name}\n",
               f"{len(ds)} samples · objects per scene {dict(sorted(n_obj.items()))}"
               f"{f' · {n_unk} unknown words' if n_unk else ''}\n",
               overall_table(results), "", level_table(results), "", g_table, ""]

        print(f"\n=== {name} ({len(ds)} samples) ===")
        print(overall_table(results))
        print()
        print(level_table(results))
        print()
        print(g_table)

        if not args.no_plots:
            plot_levels(results, os.path.join(args.out_dir, f"{name}_levels.png"),
                        f"Grounding accuracy per complexity level — {name}")
            plot_action_confusion(records["reasoner"], os.path.join(args.out_dir, f"{name}_actions.png"),
                                  f"Action sequences, Reasoner — {name}")
            plot_examples(ds.raw_data, records["reasoner"], ds.joint_names,
                          os.path.join(args.out_dir, f"{name}_examples.png"))
            md += [f"![levels]({name}_levels.png)\n", f"![actions]({name}_actions.png)\n",
                   f"![examples]({name}_examples.png)\n"]

    with open(os.path.join(args.out_dir, "results.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=lambda o: None if isinstance(o, float) and math.isnan(o) else o)
    print(f"\nResults written to {args.out_dir}/")


if __name__ == "__main__":
    main()
