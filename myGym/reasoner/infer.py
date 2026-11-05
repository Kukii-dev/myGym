"""
Inference script for the Reasoner module: prints the instruction, objects,
ground truth and prediction (target, reference, action sequence) per sample.

Usage:
    python -m myGym.reasoner.infer \\
        --checkpoint myGym/reasoner_checkpoints/best_reasoner.pt \\
        --data myGym/reasoner/dataset.json \\
        --n 20 \\
        --split val        # 'val', 'train' (same split as training) or 'all'
"""

import argparse
import random

import torch
from torch.utils.data import DataLoader, Subset

from myGym.reasoner.dataset import ReasonerDataset, Vocabulary, build_skeleton_adjacency, collate_fn


def load_checkpoint(ckpt_path: str):
    return torch.load(ckpt_path, map_location="cpu", weights_only=False)


def _vocab_from(mapping) -> Vocabulary:
    v = Vocabulary()
    v.token2id = dict(mapping)
    v.id2token = {i: t for t, i in v.token2id.items()}
    return v


def build_model_from_ckpt(ckpt, device):
    """Rebuild model + vocabularies from a checkpoint written by train.py."""
    from myGym.reasoner.train import build_model

    cfg = ckpt["config"]
    lang_vocab = _vocab_from(ckpt["lang_vocab"])
    action_vocab = _vocab_from(ckpt["action_vocab"])
    adjacency = build_skeleton_adjacency(ckpt.get("skeleton_parents"), cfg["num_joints"])

    model = build_model(cfg, len(lang_vocab), len(action_vocab), action_vocab.pad_id, adjacency)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, lang_vocab, action_vocab, cfg


def load_eval_dataset(path: str, lang_vocab, action_vocab, cfg) -> ReasonerDataset:
    return ReasonerDataset(
        json_path=path, lang_vocab=lang_vocab, action_vocab=action_vocab,
        max_objects=cfg["max_objects"], max_lang_tokens=cfg["max_lang_tokens"],
        max_action_len=cfg["max_action_len"], num_joints=cfg["num_joints"],
    )


def run_inference(args):
    from myGym.reasoner.train import predict_loader, split_dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.checkpoint)
    model, lang_vocab, action_vocab, cfg = build_model_from_ckpt(ckpt, device)
    print(f"Checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch', '?')}), device: {device}\n")

    dataset = load_eval_dataset(args.data, lang_vocab, action_vocab, cfg)
    train_ds, val_ds = split_dataset(dataset, cfg.get("val_split", 0.15), cfg.get("split_seed", 0))
    indices = {"val": val_ds.indices, "train": train_ds.indices}.get(args.split, range(len(dataset)))
    indices = list(indices)
    random.Random(args.seed).shuffle(indices)
    if args.n > 0:
        indices = indices[:args.n]

    loader = DataLoader(Subset(dataset, indices), batch_size=64, collate_fn=collate_fn)
    records = predict_loader(model, loader, device, action_vocab)

    print(f"{'─' * 72}\nSplit: {args.split}  |  Samples: {len(records)}\n{'─' * 72}")
    for r in records:
        raw = dataset.raw_data[r["index"]]
        objs = [f"{o['color']} {o['shape']}" for o in raw["objects"]]
        name = lambda j: objs[j] if 0 <= j < len(objs) else "none"
        ok = (r["target_pred"] == r["target_gt"] and r["ref_pred"] == r["ref_gt"]
              and r["action_pred"] == r["action_gt"])
        obj_list = "  ".join(f"[{j}]{s}{'*' if j == r['target_gt'] else ''}{'+' if j == r['ref_gt'] else ''}"
                             for j, s in enumerate(objs))
        print(f"{'✓' if ok else '✗'}  L{r['complexity']}  \"{raw['instruction']}\"  "
              f"({len(dataset._frames(raw))} gesture(s))")
        print(f"   Objects   : {obj_list}  (* = target, + = reference)")
        print(f"   Target    : pred [{r['target_pred']}] {name(r['target_pred'])}   "
              f"gt [{r['target_gt']}] {name(r['target_gt'])}")
        print(f"   Reference : pred {name(r['ref_pred'])}   gt {name(r['ref_gt'])}")
        print(f"   Actions   : pred {''.join(r['action_pred']) or '-'}   gt {''.join(r['action_gt'])}\n")

    print(f"{'─' * 72}")
    n = len(records)
    if n:
        for label, key in (("Target accuracy   ", "target"), ("Reference accuracy", "ref"),
                           ("Action exact match", "action")):
            c = sum(r[f"{key}_pred"] == r[f"{key}_gt"] for r in records)
            print(f"{label} : {c}/{n} = {c / n:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--n", type=int, default=20, help="Number of samples (0 = all)")
    parser.add_argument("--split", default="val", choices=["val", "train", "all"])
    parser.add_argument("--seed", type=int, default=0, help="Seed for sample selection")
    run_inference(parser.parse_args())


if __name__ == "__main__":
    main()
