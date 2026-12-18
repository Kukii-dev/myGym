"""
Training script for the Reasoner module.

Usage:
    python -m myGym.reasoner.train --data myGym/reasoner/dataset.json \\
        [--epochs 40] [--lr 3e-4] [--test_data myGym/reasoner/dataset_test.json]

Loss:
    L = w_obj · CE(target) + w_ref · CE(reference incl. "none") + w_act · CE(action tokens)

Metrics (overall and per complexity level):
    - Object grounding: target accuracy and macro F1, reference accuracy
    - Action sequence:  Levenshtein distance and exact match
"""

import argparse
import json
import os
import platform
import time
from collections import defaultdict
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from myGym.reasoner.model import ReasonerModel
from myGym.reasoner.dataset import ReasonerDataset, Vocabulary, collate_fn


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def levenshtein_distance(pred: List, target: List) -> int:
    """Compute Levenshtein (edit) distance between two sequences."""
    n, m = len(pred), len(target)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if pred[i - 1] == target[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def compute_f1(preds: torch.Tensor, targets: torch.Tensor, num_classes: int):
    """Macro F1 over object classes."""
    f1_scores = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().float()
        fp = ((preds == c) & (targets != c)).sum().float()
        fn = ((preds != c) & (targets == c)).sum().float()
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        if (targets == c).any():
            f1_scores.append(f1.item())
    return sum(f1_scores) / max(len(f1_scores), 1)


def strip_special(ids: List[int], vocab: Vocabulary) -> List[str]:
    """Action tokens up to the first <END>, without <START>/<PAD>."""
    out = []
    for t in ids:
        if t == vocab.end_id:
            break
        if t not in (vocab.pad_id, vocab.start_id):
            out.append(t)
    return vocab.decode(out)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def ref_targets(ref_idx: torch.Tensor, num_objects: int) -> torch.Tensor:
    """Map ref index -1 ("no reference") to the null slot N of the reference head."""
    return torch.where(ref_idx < 0, torch.full_like(ref_idx, num_objects), ref_idx)


def compute_losses(out, batch, action_pad_id: int):
    N = out["obj_logits"].size(1)
    obj_loss = F.cross_entropy(out["obj_logits"], batch["target_idx"])
    ref_loss = F.cross_entropy(out["ref_logits"], ref_targets(batch["ref_idx"], N))

    # Teacher forcing: predict the input sequence shifted left by one
    action_target = F.pad(batch["action_input"][:, 1:], (0, 1), value=action_pad_id)
    act_logits = out["action_logits"].reshape(-1, out["action_logits"].size(-1))
    action_loss = F.cross_entropy(act_logits, action_target.reshape(-1), ignore_index=action_pad_id)
    return obj_loss, ref_loss, action_loss


def gesture_dropout(batch: Dict[str, torch.Tensor], p: float) -> Dict[str, torch.Tensor]:
    """
    With probability p a sample gets the gestures of another sample in the batch
    (labels unchanged), so the model learns not to follow the gesture blindly
    when the instruction identifies the object.
    """
    B = batch["pose"].size(0)
    if p <= 0 or B < 2:
        return batch
    device = batch["pose"].device
    sel = torch.rand(B, device=device) < p
    perm = torch.randperm(B, device=device)
    fixed = perm == torch.arange(B, device=device)
    perm[fixed] = (perm[fixed] + 1) % B                    # never keep its own gesture
    batch = dict(batch)
    batch["pose"] = torch.where(sel[:, None, None, None], batch["pose"][perm], batch["pose"])
    batch["pose_mask"] = torch.where(sel[:, None], batch["pose_mask"][perm], batch["pose_mask"])
    return batch


def train_one_epoch(
    model: ReasonerModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    action_pad_id: int,
    obj_loss_weight: float = 1.0,
    action_loss_weight: float = 1.0,
    ref_loss_weight: float = 1.0,
    gesture_dropout_p: float = 0.0,
) -> Dict[str, float]:
    model.train()
    tot = defaultdict(float)
    n = 0

    for batch in loader:
        batch = gesture_dropout(to_device(batch, device), gesture_dropout_p)
        out = model(
            pose=batch["pose"], objects=batch["objects"], obj_cat=batch["obj_cat"],
            lang_tokens=batch["lang_tokens"], action_tokens=batch["action_input"],
            obj_mask=batch["obj_mask"], lang_mask=batch["lang_mask"],
            action_mask=batch["action_mask"], pose_mask=batch["pose_mask"],
        )
        obj_loss, ref_loss, action_loss = compute_losses(out, batch, action_pad_id)
        loss = (obj_loss_weight * obj_loss + ref_loss_weight * ref_loss
                + action_loss_weight * action_loss)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        B, N = out["obj_logits"].shape
        n += B
        tot["obj_loss"] += obj_loss.item() * B
        tot["ref_loss"] += ref_loss.item() * B
        tot["action_loss"] += action_loss.item() * B
        tot["obj_accuracy"] += (out["obj_logits"].argmax(-1) == batch["target_idx"]).sum().item()
        tot["ref_accuracy"] += (out["ref_logits"].argmax(-1)
                                == ref_targets(batch["ref_idx"], N)).sum().item()

    return {k: v / n for k, v in tot.items()}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_loader(
    model: ReasonerModel,
    loader: DataLoader,
    device: torch.device,
    action_vocab: Vocabulary,
) -> List[Dict]:
    """One prediction record per sample ("index" = dataset index)."""
    model.eval()
    records = []
    for batch in loader:
        batch = to_device(batch, device)
        result = model.predict(
            pose=batch["pose"], objects=batch["objects"], obj_cat=batch["obj_cat"],
            lang_tokens=batch["lang_tokens"], obj_mask=batch["obj_mask"],
            lang_mask=batch["lang_mask"], pose_mask=batch["pose_mask"],
            start_token_id=action_vocab.start_id, end_token_id=action_vocab.end_id,
        )
        for i in range(batch["pose"].size(0)):
            records.append({
                "index":       int(batch["index"][i]),
                "complexity":  int(batch["complexity"][i]),
                "target_gt":   int(batch["target_idx"][i]),
                "target_pred": int(result["obj_idx"][i]),
                "ref_gt":      int(batch["ref_idx"][i]),
                "ref_pred":    int(result["ref_idx"][i]),
                "action_gt":   strip_special(batch["action_input"][i].tolist(), action_vocab),
                "action_pred": strip_special(result["action_seq"][i].tolist(), action_vocab),
            })
    return records


def summarize(records: List[Dict], num_objects: int) -> Dict[str, float]:
    """Aggregate prediction records into metrics (action metrics are NaN if action_pred is None)."""
    if not records:
        return {}
    n = len(records)
    obj_ok = [r["target_pred"] == r["target_gt"] for r in records]
    ref_ok = [r["ref_pred"] == r["ref_gt"] for r in records]
    metrics = {
        "n": n,
        "obj_accuracy": sum(obj_ok) / n,
        "obj_f1": compute_f1(torch.tensor([r["target_pred"] for r in records]),
                             torch.tensor([r["target_gt"] for r in records]), num_objects),
        "ref_accuracy": sum(ref_ok) / n,
        "action_levenshtein": float("nan"),
        "action_exact": float("nan"),
        "task_success": float("nan"),
    }
    if all(r["action_pred"] is not None for r in records):
        act_ok = [r["action_pred"] == r["action_gt"] for r in records]
        metrics["action_levenshtein"] = sum(
            levenshtein_distance(r["action_pred"], r["action_gt"]) for r in records) / n
        metrics["action_exact"] = sum(act_ok) / n
        metrics["task_success"] = sum(all(ok) for ok in zip(obj_ok, ref_ok, act_ok)) / n
    return metrics


def summarize_by(records: List[Dict], key: str, num_objects: int) -> Dict[str, Dict[str, float]]:
    groups = defaultdict(list)
    for r in records:
        groups[r[key]].append(r)
    return {k: summarize(v, num_objects) for k, v in sorted(groups.items())}


def evaluate(model, loader, device, action_vocab, num_objects: int = 16) -> Dict:
    records = predict_loader(model, loader, device, action_vocab)
    metrics = summarize(records, num_objects)
    metrics["by_level"] = summarize_by(records, "complexity", num_objects)
    return metrics


def _fmt_level_table(by_level: Dict) -> str:
    rows = ["  level      n   obj_acc  ref_acc  act_exact  lev    task_ok"]
    for lv, m in by_level.items():
        rows.append(f"  L{lv:<5} {m['n']:5d}   {m['obj_accuracy']:.3f}    {m['ref_accuracy']:.3f}"
                    f"    {m['action_exact']:.3f}     {m['action_levenshtein']:.2f}   {m['task_success']:.3f}")
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Model / data helpers (shared with infer.py and evaluate.py)
# ---------------------------------------------------------------------------

RAY_PRIOR_JOINTS = ("r_elbow_base", "r_wristz")     # elbow → wrist, see thesis_analysis.py


def ray_prior_from(joint_names) -> Optional[tuple]:
    if joint_names and all(j in joint_names for j in RAY_PRIOR_JOINTS):
        return tuple(joint_names.index(j) for j in RAY_PRIOR_JOINTS)
    return None


def build_model(cfg: Dict, lang_vocab_size: int, action_vocab_size: int,
                action_pad_id: int, adjacency: Optional[torch.Tensor] = None,
                ray_prior: Optional[tuple] = None) -> ReasonerModel:
    return ReasonerModel(
        num_joints=cfg["num_joints"],
        lang_vocab_size=lang_vocab_size,
        cat_embed_dim=cfg.get("cat_embed_dim") or cfg["d_model"],
        action_vocab_size=action_vocab_size,
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        max_action_len=cfg["max_action_len"],
        max_seq_len=cfg["max_lang_tokens"],
        pad_token_id=action_pad_id,
        adjacency=adjacency,
        ray_prior=ray_prior,
    )


def hardware_info(device: torch.device) -> Dict[str, str]:
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    info = {"device": str(device), "cpu": cpu, "cpu_threads": str(torch.get_num_threads()),
            "torch": torch.__version__}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


def split_dataset(dataset, val_split: float, seed: int):
    val_size = max(1, int(len(dataset) * val_split))
    gen = torch.Generator().manual_seed(seed)
    return random_split(dataset, [len(dataset) - val_size, val_size], generator=gen)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train the Reasoner module")
    parser.add_argument("--data", type=str, required=True, help="Path to JSON dataset")
    parser.add_argument("--test_data", type=str, default=None,
                        help="Held-out dataset evaluated with the best checkpoint")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--cat_embed_dim", type=int, default=None,
                        help="Categorical embedding dim (default d_model = shared with words)")
    parser.add_argument("--num_joints", type=int, default=None,
                        help="Skeleton joints (default: inferred from the dataset)")
    parser.add_argument("--max_objects", type=int, default=16)
    parser.add_argument("--max_lang_tokens", type=int, default=32)
    parser.add_argument("--max_action_len", type=int, default=16)
    parser.add_argument("--val_split", type=float, default=0.15)
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="myGym/reasoner/checkpoints")
    parser.add_argument("--obj_loss_weight", type=float, default=1.0)
    parser.add_argument("--ref_loss_weight", type=float, default=1.0)
    parser.add_argument("--action_loss_weight", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--gesture_dropout", type=float, default=0.3,
                        help="Probability that a training sample gets another sample's gestures")
    parser.add_argument("--no_ray_prior", action="store_true",
                        help="Ablation: pointing ray learned from uniform joint attention")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    torch.manual_seed(args.split_seed)

    # --- Dataset ---
    dataset = ReasonerDataset(
        json_path=args.data,
        max_objects=args.max_objects,
        max_lang_tokens=args.max_lang_tokens,
        max_action_len=args.max_action_len,
        num_joints=args.num_joints,
    )
    args.num_joints = dataset.num_joints
    train_ds, val_ds = split_dataset(dataset, args.val_split, args.split_seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, collate_fn=collate_fn)

    print(f"Dataset: {len(dataset)} samples ({len(train_ds)} train / {len(val_ds)} val)")
    print(f"Skeleton: {dataset.num_joints} joints, "
          f"{'URDF skeleton graph' if dataset.skeleton_parents else 'fully connected'}")
    print(f"Language vocab: {len(dataset.lang_vocab)} tokens")
    print(f"Action vocab:   {len(dataset.action_vocab)} tokens")

    # --- Model ---
    cfg = vars(args)
    pad_id = dataset.action_vocab.pad_id
    ray_prior = None if args.no_ray_prior else ray_prior_from(dataset.joint_names)
    print(f"Pointing ray init: {RAY_PRIOR_JOINTS if ray_prior else 'uniform'}")
    model = build_model(cfg, len(dataset.lang_vocab), len(dataset.action_vocab),
                        pad_id, dataset.adjacency(), ray_prior).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    best_score = -float("inf")
    best_path = os.path.join(args.save_dir, "best_reasoner.pt")

    def ckpt_payload(epoch, val_metrics=None):
        return {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_metrics": val_metrics,
            "config": cfg,
            "lang_vocab": dataset.lang_vocab.token2id,
            "action_vocab": dataset.action_vocab.token2id,
            "skeleton_parents": dataset.skeleton_parents,
            "joint_names": dataset.joint_names,
        }

    history = {"hardware": hardware_info(device), "config": cfg, "epochs": [],
               "best_epoch": None, "train_time_s": None}
    history_path = os.path.join(args.save_dir, "history.json")
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t_epoch = time.perf_counter()
        tm = train_one_epoch(
            model, train_loader, optimizer, device, action_pad_id=pad_id,
            obj_loss_weight=args.obj_loss_weight,
            action_loss_weight=args.action_loss_weight,
            ref_loss_weight=args.ref_loss_weight,
            gesture_dropout_p=args.gesture_dropout,
        )
        vm = evaluate(model, val_loader, device, dataset.action_vocab, num_objects=args.max_objects)
        lr = scheduler.get_last_lr()[0]
        scheduler.step()

        print(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"loss obj={tm['obj_loss']:.3f} ref={tm['ref_loss']:.3f} act={tm['action_loss']:.3f}  "
            f"train obj={tm['obj_accuracy']:.3f} ref={tm['ref_accuracy']:.3f}  |  "
            f"val obj={vm['obj_accuracy']:.3f} f1={vm['obj_f1']:.3f} ref={vm['ref_accuracy']:.3f} "
            f"lev={vm['action_levenshtein']:.3f} exact={vm['action_exact']:.3f} task={vm['task_success']:.3f}"
        )

        # Model selection on all three heads
        score = vm["obj_accuracy"] + vm["ref_accuracy"] + vm["action_exact"]
        if score > best_score:
            best_score = score
            torch.save(ckpt_payload(epoch, vm), best_path)
            history["best_epoch"] = epoch
            print(f"  -> Saved best model (task_success={vm['task_success']:.3f})")

        history["epochs"].append({
            "epoch": epoch, "lr": lr, "time_s": time.perf_counter() - t_epoch,
            "train": {k: float(v) for k, v in tm.items()},
            "val": {k: float(v) for k, v in vm.items() if k != "by_level"},
        })
        history["train_time_s"] = time.perf_counter() - t_start
        with open(history_path, "w") as f:
            json.dump(history, f, indent=1)

    torch.save(ckpt_payload(args.epochs, vm), os.path.join(args.save_dir, "final_reasoner.pt"))
    hw = history["hardware"]
    print(f"\nTraining time: {history['train_time_s'] / 60:.1f} min "
          f"({history['train_time_s'] / args.epochs:.1f} s/epoch) on {hw['device']}, "
          f"{hw['cpu']}, {hw['cpu_threads']} threads{', ' + hw['gpu'] if 'gpu' in hw else ''}")

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    print(f"\nTraining complete. Best epoch {best['epoch']} — validation per level:")
    print(_fmt_level_table(best["val_metrics"]["by_level"]))

    if args.test_data:
        test_ds = ReasonerDataset(
            json_path=args.test_data, lang_vocab=dataset.lang_vocab,
            action_vocab=dataset.action_vocab, max_objects=args.max_objects,
            max_lang_tokens=args.max_lang_tokens, max_action_len=args.max_action_len,
            num_joints=args.num_joints,
        )
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, collate_fn=collate_fn)
        tm = evaluate(model, test_loader, device, dataset.action_vocab, num_objects=args.max_objects)
        print(f"\nTest set ({args.test_data}, {len(test_ds)} samples): "
              f"obj={tm['obj_accuracy']:.3f} ref={tm['ref_accuracy']:.3f} "
              f"exact={tm['action_exact']:.3f} task={tm['task_success']:.3f}")
        print(_fmt_level_table(tm["by_level"]))


if __name__ == "__main__":
    main()
