"""
Dataset generator for the Reasoner module.

Every sample is one simulated ``reach_gesture`` episode: the human points at
objects on the table and a natural-language instruction is generated for the
same scene. Episodes are drawn from four complexity levels:

  L1 basic        3 objects, distinct colors, 1 gesture ("pick up this red cube")
  L2 attributes   3-4 objects, shared colors across shapes
                  ("point at the red sphere" while a red cube is also present)
  L3 relational   3-5 objects, 1 gesture, a second object as spatial descriptor
                  or destination ("pick up the cube to the left of the green sphere")
  L4 two_gesture  4-5 objects, gestures at the target and then at the destination
                  ("move this red cube to this green pyramid")

Shapes are sampled per object, so scenes mix shapes; with probability
``uniform_shape_prob`` all objects share one shape.

Output: ``{"meta": {...}, "samples": [...]}``, meta holds the skeleton graph
used by the GCN encoder. Actions follow the myGym AGMDW convention
(A=approach, G=grasp, M=move, D=drop, W=withdraw).

Usage:
    python -m myGym.reasoner.generate_dataset \\
        --config  myGym/configs/train_gesture_tiago.json \\
        --episodes 6000 \\
        --output  myGym/reasoner/dataset.json
"""

import argparse
import copy
import json
import os
import random
import traceback
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import commentjson as _json_mod
except ImportError:
    import json as _json_mod

import myGym.utils.colors as cs
from myGym.envs.natural_language import GestureLanguageGenerator


# ---------------------------------------------------------------------------
# Variability tables
# ---------------------------------------------------------------------------

# Shapes in myGym/envs/objects/geometric/urdf/
AVAILABLE_SHAPES = ["cube", "sphere", "cylinder", "prism", "pyramid"]

AVAILABLE_COLORS = list(cs.OPAQUE_COLOR_DICT.keys())

SINGLE_GESTURE_ACTION_MAP: Dict[str, List[str]] = {
    "point":   ["A"],
    "pick_up": ["A", "G"],
    "move":    ["A", "G", "M", "D", "W"],
}
TWO_GESTURE_ACTION_MAP: Dict[str, List[str]] = {
    "move_to": ["A", "G", "M", "D", "W"],
}

LEVELS: Dict[int, Dict[str, Any]] = {
    1: dict(name="basic",       n_objects=(3, 3), share_colors=False, relational=False, gestures=1),
    2: dict(name="attributes",  n_objects=(3, 4), share_colors=True,  relational=False, gestures=1),
    3: dict(name="relational",  n_objects=(3, 5), share_colors=True,  relational=True,  gestures=1),
    4: dict(name="two_gesture", n_objects=(4, 5), share_colors=True,  relational=True,  gestures=2),
}

# Minimal horizontal distance between object centres [m]
MIN_OBJECT_SEPARATION = 0.08


# ---------------------------------------------------------------------------
# Data extraction helpers
# ---------------------------------------------------------------------------

def _get_human_pose(ue) -> List[List[float]]:
    """World-space [x,y,z] for every human model link. Index 0 = base."""
    p = ue.p
    bid = ue.human.body_id
    base_pos, _ = p.getBasePositionAndOrientation(bid)
    joints = [list(base_pos)]
    for i in range(ue.human.n_joints):
        joints.append(list(p.getLinkState(bid, i)[0]))
    return joints


def _get_skeleton_meta(ue) -> Dict[str, Any]:
    """Joint names and parent pose index of every point of _get_human_pose() (-1 = base)."""
    p = ue.p
    bid = ue.human.body_id
    names = ["base"]
    parents = [-1]
    for i in range(ue.human.n_joints):
        info = p.getJointInfo(bid, i)
        names.append(info[12].decode("utf-8"))
        parents.append(info[16] + 1)          # link -1 (base) → pose index 0
    return {"joint_names": names, "skeleton_parents": parents}


def _classify_size(dims: List[float]) -> str:
    vol = dims[0] * dims[1] * dims[2]
    if vol < 5e-4:
        return "small"
    if vol < 5e-3:
        return "medium"
    return "large"


def _object_to_dict(obj, color_name: str) -> Dict[str, Any]:
    try:
        size = _classify_size(obj.get_cuboid_dimensions())
    except Exception:
        size = "unknown"
    return {
        "position":    list(obj.get_position()),
        "orientation": list(obj.get_orientation_euler()),
        "color":       color_name,
        "shape":       GestureLanguageGenerator._get_object_shape(obj),
        "size":        size,
        "texture":     "smooth",
    }


def _settle(ue, sim_steps: int):
    for _ in range(sim_steps):
        ue.p.stepSimulation()


def _min_separation(objs) -> float:
    pts = np.array([o.get_position()[:2] for o in objs])
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    d[np.diag_indices(len(objs))] = np.inf
    return float(d.min())


# ---------------------------------------------------------------------------
# Scene attribute sampling
# ---------------------------------------------------------------------------

def _sample_shapes(rng: random.Random, n: int, uniform_prob: float) -> List[str]:
    """Per-object shapes; mixed scenes contain at least 2 distinct shapes."""
    if rng.random() < uniform_prob:
        return [rng.choice(AVAILABLE_SHAPES)] * n
    k = rng.randint(2, min(n, len(AVAILABLE_SHAPES)))   # number of distinct shapes
    distinct = rng.sample(AVAILABLE_SHAPES, k)
    shapes = distinct + [rng.choice(distinct) for _ in range(n - k)]
    rng.shuffle(shapes)
    return shapes


def _assign_colors(
    rng: random.Random,
    shapes: List[str],
    target_idx: int,
    share_colors: bool,
    share_prob: float = 0.75,
) -> List[str]:
    """
    Colors with unique (color, shape) pairs, so the target is always describable
    as "the <color> <shape>". With share_colors, colors repeat across shapes and
    with probability share_prob another shape gets the target's color.
    """
    n = len(shapes)
    if not share_colors:
        return rng.sample(AVAILABLE_COLORS, n)

    colors: List[Optional[str]] = [None] * n
    used = set()
    colors[target_idx] = rng.choice(AVAILABLE_COLORS)
    used.add((colors[target_idx], shapes[target_idx]))

    if rng.random() < share_prob:
        cands = [i for i in range(n) if i != target_idx and shapes[i] != shapes[target_idx]]
        if cands:
            j = rng.choice(cands)
            colors[j] = colors[target_idx]
            used.add((colors[j], shapes[j]))

    order = [i for i in range(n) if colors[i] is None]
    rng.shuffle(order)
    for i in order:
        options = [c for c in AVAILABLE_COLORS if (c, shapes[i]) not in used]
        colors[i] = rng.choice(options)
        used.add((colors[i], shapes[i]))
    return colors  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Per-episode collection
# ---------------------------------------------------------------------------

def _reset_scene(env, shapes: List[str], base_goal_defs: List[Dict], max_tries: int = 20) -> bool:
    """Spawn one object per shape; resample until objects do not overlap."""
    ue = env.unwrapped
    ue.task_objects_dict["goal"] = [
        dict(copy.deepcopy(base_goal_defs[i % len(base_goal_defs)]), obj_name=shape)
        for i, shape in enumerate(shapes)
    ]
    for _ in range(max_tries):
        env.reset()
        objs = getattr(ue, "gesture_cubes", None)
        if objs and len(objs) == len(shapes) and _min_separation(objs) >= MIN_OBJECT_SEPARATION:
            return True
    return False


def _collect_episode(
    env,
    rng: random.Random,
    sim_steps: int,
    verbose: bool,
    level: int,
    base_goal_defs: List[Dict],
    n_objects_override: Tuple[Optional[int], Optional[int]] = (None, None),
    uniform_shape_prob: float = 0.2,
) -> Tuple[Optional[Dict], Optional[str]]:
    """
    Collect one sample of the given level. Gesture 1 points at the target,
    in L4 gesture 2 points at the destination.
    """
    ue = env.unwrapped
    spec = LEVELS[level]

    lo, hi = spec["n_objects"]
    lo = n_objects_override[0] or lo
    hi = max(lo, n_objects_override[1] or hi)
    n = rng.randint(lo, hi)

    # 1. Scene (the human points at a random object on reset)
    shapes = _sample_shapes(rng, n, uniform_shape_prob)
    if not _reset_scene(env, shapes, base_goal_defs):
        return None, "could not place objects without overlap"

    all_objs = ue.gesture_cubes
    target_obj = getattr(ue, "human_target_object", None)
    if target_obj is None:
        return None, "human_target_object is None"
    target_idx = all_objs.index(target_obj)
    shapes = [GestureLanguageGenerator._get_object_shape(o) for o in all_objs]

    # 2. Colors (override the env's colors)
    colors = _assign_colors(rng, shapes, target_idx, spec["share_colors"])
    for obj, color_name in zip(all_objs, colors):
        obj.set_color(cs.name_to_rgba(color_name))

    # 3. Let the IK settle, then record the target gesture
    _settle(ue, sim_steps)
    poses = [_get_human_pose(ue)]

    # 4. Instruction (+ second gesture for L4)
    if spec["gestures"] == 2:
        candidates = [o for o in all_objs if o is not target_obj]
        ref_obj = rng.choice(candidates)
        ref_idx = all_objs.index(ref_obj)

        ue.human.point_finger_at(position=ref_obj.get_position(), use_pointing_ik=True)
        _settle(ue, sim_steps)
        poses.append(_get_human_pose(ue))

        action_type = rng.choice(list(GestureLanguageGenerator.TWO_GESTURE_TEMPLATES.keys()))
        phrase_meta = ue.gesture_nl.generate_two_gesture_phrase(
            target_obj=target_obj, ref_obj=ref_obj, action_type=action_type,
        )
        action_sequence = TWO_GESTURE_ACTION_MAP[action_type]
    else:
        action_type = rng.choice(list(GestureLanguageGenerator.PHRASE_TEMPLATES.keys()))
        phrase_meta = ue.gesture_nl.generate_phrase(
            target_obj=target_obj, all_objects=all_objs,
            action_type=action_type, relational=spec["relational"],
        )
        ref_idx = phrase_meta.get("ref_index", -1)
        action_sequence = SINGLE_GESTURE_ACTION_MAP[action_type]

    objects_data = [_object_to_dict(o, c) for o, c in zip(all_objs, colors)]

    sample = {
        "poses":                poses,
        "objects":              objects_data,
        "instruction":          phrase_meta["phrase"],
        "target_object_idx":    target_idx,
        "reference_object_idx": ref_idx,
        "action_sequence":      list(action_sequence),
        "num_gestures":         len(poses),
        "num_objects":          n,
        "complexity":           level,
        "complexity_name":      spec["name"],
        "action_type":          action_type,
        "ref_role":             phrase_meta.get("ref_role") if ref_idx >= 0 else None,
    }

    if verbose:
        obj_desc = [f"{o['color']} {o['shape']}" for o in objects_data]
        print(f"    level        : L{level} ({spec['name']})")
        print(f"    objects      : {obj_desc}")
        print(f"    target       : [{target_idx}] {obj_desc[target_idx]}")
        if ref_idx >= 0:
            print(f"    reference    : [{ref_idx}] {obj_desc[ref_idx]}  ({sample['ref_role']})")
        print(f"    gestures     : {len(poses)}")
        print(f"    action_type  : {action_type}")
        print(f"    instruction  : \"{sample['instruction']}\"")
        print(f"    action_seq   : {action_sequence}")
        print(f"    joints/frame : {len(poses[0])}")

    return sample, None


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def _build_env(config_path: str, gui: bool, seed: int):
    import gymnasium as gym
    import myGym.envs  # registers Gym-v0, CrowWorkspaceEnv-v0, etc.

    with open(config_path) as f:
        cfg = _json_mod.load(f)

    cfg["gui"]       = 1 if gui else 0
    cfg["visualize"] = 0
    cfg["visgym"]    = 0
    cfg["seed"]      = seed
    cfg["render"]    = "opengl" if gui else "offscreen"

    if cfg.get("task_type") not in ("reach_gesture", "AG"):
        print(f"[WARNING] task_type='{cfg.get('task_type')}' is not 'reach_gesture'.")

    env = gym.make(
        cfg["env_name"],
        workspace              = cfg["workspace"],
        robot                  = cfg["robot"],
        robot_action           = cfg.get("robot_action", "joints"),
        robot_init_joint_poses = cfg.get("robot_init", "default"),
        max_velocity           = cfg.get("max_velocity", 3),
        max_force              = cfg.get("max_force", 200),
        task_type              = cfg["task_type"],
        task_objects           = cfg["task_objects"],
        observation            = cfg.get("observation", {
                                     "actual_state": "obj_6D",
                                     "goal_state":   "obj_6D",
                                 }),
        distractors            = cfg.get("distractors", {
                                     "list": None, "moveable": 0,
                                     "constant_speed": 0, "movement_dims": 3,
                                     "movement_endpoints": [-0.3, 0.3, 0.4, 0.7, 0.1, 0.3],
                                 }),
        used_objects           = cfg.get("used_objects", {"num_range": [0, 0], "obj_list": []}),
        active_cameras         = cfg.get("camera", 0),
        color_dict             = cfg.get("color_dict", {}),
        distance_type          = cfg.get("distance_type", "euclidean"),
        vae_path               = cfg.get("vae_path"),
        yolact_path            = cfg.get("yolact_path"),
        yolact_config          = cfg.get("yolact_config"),
        action_repeat          = cfg.get("action_repeat", 1),
        render_on              = gui,
        visualize              = cfg["visualize"],
        visgym                 = cfg["visgym"],
        gui_on                 = gui,
    )

    ue = env.unwrapped
    if getattr(ue, "gesture_nl", None) is not None:
        ue.gesture_nl.rng = np.random.default_rng(seed)
    if not getattr(ue, "reach_gesture", False):
        print("[WARNING] env.reach_gesture is False — human/gesture system inactive.")
    if not hasattr(ue, "human"):
        print("[ERROR] env.human not found. Wrong workspace or task_type?")

    return env


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_int_list(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",      required=True)
    parser.add_argument("--episodes",    type=int, default=500)
    parser.add_argument("--output",      required=True)
    parser.add_argument("--levels",      type=str, default="1,2,3,4", help="Complexity levels to sample")
    parser.add_argument("--level_probs", type=str, default=None,
                        help="Comma-separated weights for --levels (default uniform)")
    parser.add_argument("--min_objects", type=int, default=None, help="Override the object count of every level")
    parser.add_argument("--max_objects", type=int, default=None)
    parser.add_argument("--uniform_shape_prob", type=float, default=0.2,
                        help="Probability that all objects in a scene share one shape")
    parser.add_argument("--sim_steps",   type=int, default=120,
                        help="Physics steps after each gesture for the arm IK to settle")
    parser.add_argument("--gui",         type=int, default=0)
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--save_every",  type=int, default=250,
                        help="Write the partial dataset every N samples (0 = only at the end)")
    parser.add_argument("--test",        action="store_true",
                        help="Collect one sample per level with full debug output then exit")
    parser.add_argument("--resume",      action="store_true",
                        help="Keep the samples already in --output and generate only the missing ones")
    args = parser.parse_args()

    existing: List[Dict] = []
    if args.resume and os.path.exists(args.output):
        with open(args.output) as f:
            prev = json.load(f)
        existing = prev["samples"] if isinstance(prev, dict) else prev
        print(f"Resuming  : {len(existing)} samples already in {args.output}")
        if len(existing) >= args.episodes:
            print("Nothing to do — the file already has --episodes samples.")
            return
    # A resumed run gets a new seed, otherwise it would regenerate the same scenes
    run_seed = (args.seed + 1_000_003 * len(existing)) % (2 ** 32) if existing else args.seed

    levels = _parse_int_list(args.levels)
    for lv in levels:
        if lv not in LEVELS:
            parser.error(f"unknown level {lv}; choose from {list(LEVELS)}")
    weights = [float(w) for w in args.level_probs.split(",")] if args.level_probs else [1.0] * len(levels)
    if len(weights) != len(levels):
        parser.error("--level_probs must have one weight per level")
    if args.test:
        args.episodes = len(levels)

    print(f"Config    : {args.config}")
    print(f"Episodes  : {args.episodes}")
    print(f"Output    : {args.output}")
    print(f"Levels    : {['L%d:%s' % (l, LEVELS[l]['name']) for l in levels]}  weights={weights}")
    print(f"Shapes    : {AVAILABLE_SHAPES}")
    print(f"Colors    : {AVAILABLE_COLORS}")
    print()

    # Object placement and the human's target choice use the global RNGs
    random.seed(run_seed)
    np.random.seed(run_seed)
    rng = random.Random(run_seed)

    print("Building environment...")
    env = _build_env(args.config, gui=bool(args.gui), seed=run_seed)
    ue = env.unwrapped
    print(f"Environment ready: {ue.__class__.__name__}\n")

    base_goal_defs = copy.deepcopy(ue.task_objects_dict.get("goal") or [
        {"obj_name": "cube", "fixed": 1, "rand_rot": 0, "sampling_area": ue.objects_area_borders}
    ])
    meta = {
        **_get_skeleton_meta(ue),
        "levels": {str(k): v["name"] for k, v in LEVELS.items()},
        "action_tokens": {"A": "approach", "G": "grasp", "M": "move", "D": "drop", "W": "withdraw"},
        "generator_args": vars(args),
    }
    if existing:
        meta["resumed_with_seed"] = run_seed

    dataset: List[Dict] = list(existing)
    errors:  List[str]  = []
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    def _save():
        tmp = args.output + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"meta": meta, "samples": dataset}, f, separators=(",", ":"))
        os.replace(tmp, args.output)          # atomic, no half-written file on a crash

    max_attempts = max(args.episodes * 2, args.episodes + 20)
    attempt = 0

    while len(dataset) < args.episodes and attempt < max_attempts:
        attempt += 1
        level = levels[len(dataset)] if args.test else rng.choices(levels, weights=weights)[0]
        verbose = args.test or len(dataset) < 3
        print(f"Sample {len(dataset) + 1:5d}/{args.episodes} (L{level}) ...",
              end="\n" if verbose else " ", flush=True)
        try:
            sample, reason = _collect_episode(
                env, rng, args.sim_steps, verbose, level, base_goal_defs,
                n_objects_override=(args.min_objects, args.max_objects),
                uniform_shape_prob=args.uniform_shape_prob,
            )
            if sample is None:
                msg = f"SKIP — {reason}"
                print(msg)
                errors.append(f"attempt{attempt}: {msg}")
                continue

            dataset.append(sample)
            if args.save_every and len(dataset) % args.save_every == 0:
                _save()
            if not verbose:
                tgt = sample["objects"][sample["target_object_idx"]]
                print(f"OK  [{tgt['color']:7s} {tgt['shape']:9s}] "
                      f"act={''.join(sample['action_sequence']):6s} \"{sample['instruction']}\"")
        except Exception as exc:
            tb = traceback.format_exc()
            msg = f"ERROR — {exc or type(exc).__name__}"
            print(msg)
            errors.append(f"attempt{attempt}: {msg}")
            if verbose:
                print("  --- traceback ---")
                for line in tb.splitlines():
                    print("  " + line)

    env.close()

    # ---- Summary ----
    print(f"\n{'=' * 60}")
    print(f"Collected : {len(dataset)} samples")
    print(f"Failed    : {len(errors)}")

    if not dataset:
        print("\n[ERROR] No samples collected.")
        if errors:
            print("First error:", errors[0])
        return

    shapes      = Counter(o["shape"] for s in dataset for o in s["objects"])
    colors      = Counter(o["color"] for s in dataset for o in s["objects"])
    act_seqs    = Counter("".join(s["action_sequence"]) for s in dataset)
    lvls        = Counter(s["complexity"] for s in dataset)
    n_distinct  = Counter(len({o["shape"] for o in s["objects"]}) for s in dataset)
    n_objs      = Counter(s["num_objects"] for s in dataset)
    print("\nDataset statistics:")
    print(f"  Levels             : {dict(sorted(lvls.items()))}")
    print(f"  Objects / scene    : {dict(sorted(n_objs.items()))}")
    print(f"  Distinct shapes/sc.: {dict(sorted(n_distinct.items()))}")
    print(f"  Shapes             : {dict(shapes)}")
    print(f"  Colors             : {dict(colors)}")
    print(f"  Action seqs        : {dict(act_seqs)}")

    _save()
    print(f"\nSaved to : {args.output}")


if __name__ == "__main__":
    main()
