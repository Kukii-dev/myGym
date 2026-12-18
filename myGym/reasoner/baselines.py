"""
Rule-based baselines for comparison with the learned Reasoner.

  gesture_only   – target = object closest to the elbow → wrist ray of
                   gesture 1, reference = ray of gesture 2; no action sequence.
                   The wrist is a standard keypoint of human pose estimators;
                   `thesis_analysis.py` compares it with other joint pairs
                   (fingertip, palm, finger segment, shoulder, head).
  language_only  – parses "<color>? <shape>" mentions (1st = target,
                   2nd = reference), resolves "next to" / "to the left|right of"
                   geometrically, action from the verb; ambiguity → random choice.
  rule_fusion    – language filters the candidates, the pointing ray picks among
                   them (hand-written counterpart of the probabilistic reasoner
                   of Prochazka et al., ICAR 2025).

All baselines return records in the same format as train.predict_loader().
"""

import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SHAPES = ["cube", "sphere", "cylinder", "prism", "pyramid"]
MOVE_VERBS = {"move", "put", "place", "take", "bring"}
PICK_VERBS = {"pick", "grab"}

# Human's left is −y (the human faces −x)
LEFT_AXIS, LEFT_SIGN = 1, -1

# Pointing ray joints; default pose indices for data without joint names
RAY_FROM_JOINT, RAY_TO_JOINT = "r_elbow_base", "r_wristz"
DEFAULT_RAY_FROM, DEFAULT_RAY_TO = 13, 17

def ray_indices(joint_names: Optional[Sequence[str]]) -> Tuple[int, int]:
    if joint_names and RAY_FROM_JOINT in joint_names and RAY_TO_JOINT in joint_names:
        return joint_names.index(RAY_FROM_JOINT), joint_names.index(RAY_TO_JOINT)
    return DEFAULT_RAY_FROM, DEFAULT_RAY_TO


def ray_distances(frame: Sequence[Sequence[float]], positions: np.ndarray,
                  i_from: int, i_to: int) -> np.ndarray:
    """Perpendicular distance of each object to the pointing ray (behind the hand = ∞)."""
    if max(i_from, i_to) >= len(frame):          # shorter skeleton: last two points
        i_from, i_to = len(frame) - 2, len(frame) - 1
    p0, p1 = np.asarray(frame[i_from]), np.asarray(frame[i_to])
    d = p1 - p0
    d = d / (np.linalg.norm(d) + 1e-9)
    rel = positions - p0
    t = rel @ d
    dist = np.linalg.norm(rel - t[:, None] * d[None, :], axis=1)
    dist[t < 0] = np.inf
    return dist


# ---------------------------------------------------------------------------
# Language parsing
# ---------------------------------------------------------------------------

def parse_mentions(tokens: List[str], colors: set) -> List[Tuple[Optional[str], str]]:
    """Ordered (color|None, shape) mentions of objects in the instruction."""
    out = []
    for i, tok in enumerate(tokens):
        if tok in SHAPES:
            color = tokens[i - 1] if i > 0 and tokens[i - 1] in colors else None
            out.append((color, tok))
    return out


def parse_action(tokens: List[str]) -> List[str]:
    toks = set(tokens)
    if toks & MOVE_VERBS:
        return ["A", "G", "M", "D", "W"]
    if toks & PICK_VERBS:
        return ["A", "G"]
    return ["A"]


def _candidates(mention, objects) -> List[int]:
    color, shape = mention
    return [i for i, o in enumerate(objects)
            if o["shape"] == shape and (color is None or o["color"] == color)]


def _apply_relation(cands: List[int], ref: int, tokens: List[str], objects) -> List[int]:
    """Filter target candidates by their relation to a resolved reference object."""
    pos = np.array([o["position"] for o in objects])
    cands = [c for c in cands if c != ref]
    if not cands:
        return cands
    if "left" in tokens or "right" in tokens:
        want_left = "left" in tokens
        lateral = [LEFT_SIGN * (pos[c][LEFT_AXIS] - pos[ref][LEFT_AXIS]) for c in cands]
        kept = [c for c, l in zip(cands, lateral) if (l > 0) == want_left]
        return kept or cands
    if "next" in tokens:
        dist = [np.linalg.norm(pos[c][:2] - pos[ref][:2]) for c in cands]
        return [cands[int(np.argmin(dist))]]
    return cands


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def _frames(sample) -> List:
    return sample["poses"] if "poses" in sample else [sample["pose"]]


def _record(idx, sample, target, ref, action) -> Dict:
    return {
        "index": idx,
        "complexity": int(sample.get("complexity", 0)),
        "target_gt": sample["target_object_idx"],
        "target_pred": int(target),
        "ref_gt": sample.get("reference_object_idx", -1),
        "ref_pred": int(ref),
        "action_gt": list(sample["action_sequence"]),
        "action_pred": action,
    }


def run_baseline(name: str, samples: List[Dict], joint_names=None, seed: int = 0) -> List[Dict]:
    rng = random.Random(seed)
    i_from, i_to = ray_indices(joint_names)
    colors = {o["color"] for s in samples for o in s["objects"]}
    records = []

    for idx, s in enumerate(samples):
        objs = s["objects"]
        pos = np.array([o["position"] for o in objs])
        frames = _frames(s)
        tokens = s["instruction"].lower().split()

        ray_t = ray_distances(frames[0], pos, i_from, i_to)
        ray_r = ray_distances(frames[1], pos, i_from, i_to) if len(frames) > 1 else None

        if name == "gesture_only":
            target = int(np.argmin(ray_t))
            ref = int(np.argmin(ray_r)) if ray_r is not None else -1
            records.append(_record(idx, s, target, ref, None))
            continue

        use_gesture = name == "rule_fusion"
        mentions = parse_mentions(tokens, colors)
        descriptor = not (set(tokens) & MOVE_VERBS)    # pick/point: ref describes the target

        def pick(cands: List[int], ray: Optional[np.ndarray]) -> int:
            if not cands:
                cands = list(range(len(objs)))
            if len(cands) == 1:
                return cands[0]
            if use_gesture and ray is not None:
                return min(cands, key=lambda c: ray[c])
            return rng.choice(cands)

        # reference first, it may be needed to resolve the target
        ref = -1
        if len(mentions) >= 2:
            ref = pick(_candidates(mentions[1], objs), ray_r)

        t_cands = _candidates(mentions[0], objs) if mentions else list(range(len(objs)))
        if ref >= 0 and descriptor:
            t_cands = _apply_relation(t_cands, ref, tokens, objs)
        elif ref >= 0:
            t_cands = [c for c in t_cands if c != ref] or t_cands
        target = pick(t_cands, ray_t)

        records.append(_record(idx, s, target, ref, parse_action(tokens)))
    return records


BASELINES = ["gesture_only", "language_only", "rule_fusion"]
