"""
Dataset and vocabulary utilities for the Reasoner module.

JSON dataset schema — a plain list of samples (legacy) or
``{"meta": {...}, "samples": [...]}`` as written by generate_dataset.py:
```json
{
  "meta": {
    "joint_names":      ["base", "head", ...],     // K pose points
    "skeleton_parents": [-1, 0, 0, 2, ...]         // parent pose index per point
  },
  "samples": [
    {
      "poses": [[[x,y,z], ...], ...],      // T gesture frames x K joints (legacy: "pose": K x 3)
      "objects": [
        {"position": [x, y, z], "orientation": [roll, pitch, yaw],
         "size": "small", "color": "red", "shape": "cube", "texture": "smooth"}, ...
      ],
      "instruction": "pick up the red cube",
      "target_object_idx": 0,
      "reference_object_idx": -1,          // reference / destination object (-1 = none)
      "action_sequence": ["A", "G", "M", "D", "W"],
      "complexity": 1
    }, ...
  ]
}
```
"""

import json
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# Embedded object attributes, in obj_cat column order
OBJECT_CATEGORICAL_PROPS = ["color", "shape", "size", "texture"]


def load_dataset_file(json_path: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Return (samples, meta) for both dataset formats."""
    with open(json_path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data["samples"], data.get("meta", {})
    return data, {}


def build_skeleton_adjacency(parents: Optional[List[int]], num_joints: int) -> torch.Tensor:
    """Symmetric (K, K) skeleton adjacency from a parent list (fully connected if None)."""
    if not parents:
        return torch.ones(num_joints, num_joints)
    adj = torch.zeros(num_joints, num_joints)
    for child, parent in enumerate(parents[:num_joints]):
        if 0 <= parent < num_joints:
            adj[child, parent] = 1.0
            adj[parent, child] = 1.0
    return adj


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

class Vocabulary:
    """Simple token <-> id mapping with special tokens."""

    PAD = "<PAD>"
    START = "<START>"
    END = "<END>"
    UNK = "<UNK>"
    SPECIAL_TOKENS = [PAD, START, END, UNK]

    def __init__(self, tokens: Optional[List[str]] = None):
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}
        for tok in self.SPECIAL_TOKENS + list(tokens or []):
            self._add(tok)

    def _add(self, token: str) -> int:
        if token not in self.token2id:
            idx = len(self.token2id)
            self.token2id[token] = idx
            self.id2token[idx] = token
        return self.token2id[token]

    def encode(self, tokens: List[str]) -> List[int]:
        unk_id = self.token2id[self.UNK]
        return [self.token2id.get(t, unk_id) for t in tokens]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.id2token.get(i, self.UNK) for i in ids]

    @property
    def pad_id(self) -> int:
        return self.token2id[self.PAD]

    @property
    def start_id(self) -> int:
        return self.token2id[self.START]

    @property
    def end_id(self) -> int:
        return self.token2id[self.END]

    def __len__(self) -> int:
        return len(self.token2id)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ReasonerDataset(Dataset):
    """
    Args:
        json_path:        path to the JSON dataset
        lang_vocab:       language vocabulary (built if None); it also contains every
                          object attribute value, so words and attributes share embeddings
        action_vocab:     action vocabulary (built if None)
        max_objects:      pad / truncate object list to this length
        max_lang_tokens:  pad / truncate language tokens
        max_action_len:   pad / truncate action sequence (incl. START/END)
        num_joints:       skeleton joint count; None → inferred from the data
    """

    def __init__(
        self,
        json_path: str,
        lang_vocab: Optional[Vocabulary] = None,
        action_vocab: Optional[Vocabulary] = None,
        max_objects: int = 16,
        max_lang_tokens: int = 32,
        max_action_len: int = 16,
        num_joints: Optional[int] = None,
    ):
        super().__init__()
        self.raw_data, self.meta = load_dataset_file(json_path)
        self.max_objects = max_objects
        self.max_lang_tokens = max_lang_tokens
        self.max_action_len = max_action_len
        self.num_joints = num_joints or (len(self._frames(self.raw_data[0])[0]) if self.raw_data else 18)

        if lang_vocab is None:
            words = set()
            for s in self.raw_data:
                words.update(s["instruction"].lower().split())
                words.update(str(o[p]).lower() for o in s["objects"]
                             for p in OBJECT_CATEGORICAL_PROPS if o.get(p))
            lang_vocab = Vocabulary(sorted(words))
        self.lang_vocab = lang_vocab

        if action_vocab is None:
            action_vocab = Vocabulary(sorted({a for s in self.raw_data for a in s["action_sequence"]}))
        self.action_vocab = action_vocab

    @property
    def skeleton_parents(self) -> Optional[List[int]]:
        return self.meta.get("skeleton_parents")

    @property
    def joint_names(self) -> Optional[List[str]]:
        return self.meta.get("joint_names")

    def adjacency(self) -> torch.Tensor:
        return build_skeleton_adjacency(self.skeleton_parents, self.num_joints)

    def __len__(self) -> int:
        return len(self.raw_data)

    @staticmethod
    def _frames(sample: Dict[str, Any]) -> List[List[List[float]]]:
        """Pose frames (T, K, 3); legacy samples have a single `pose` (K, 3)."""
        return sample["poses"] if "poses" in sample else [sample["pose"]]

    @staticmethod
    def _pad(ids: List[int], length: int, pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pad / truncate to length; returns (ids, mask with True = padding)."""
        n = min(len(ids), length)
        mask = torch.zeros(length, dtype=torch.bool)
        mask[n:] = True
        return torch.tensor(ids[:n] + [pad_id] * (length - n), dtype=torch.long), mask

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.raw_data[idx]
        K = self.num_joints

        frames = [(f + [[0.0, 0.0, 0.0]] * K)[:K] for f in self._frames(sample)]

        # Objects: continuous (N, 6) and categorical ids in the language vocab (N, 4)
        objs = sample["objects"][: self.max_objects]
        n_obj = len(objs)
        obj_cont = [list(o.get("position", [0.0] * 3)) + list(o.get("orientation", [0.0] * 3))
                    for o in objs]
        obj_cat = [self.lang_vocab.encode([str(o.get(p, "")).lower() for p in OBJECT_CATEGORICAL_PROPS])
                   for o in objs]
        n_pad = self.max_objects - n_obj
        obj_cont += [[0.0] * 6] * n_pad
        obj_cat += [[self.lang_vocab.pad_id] * len(OBJECT_CATEGORICAL_PROPS)] * n_pad
        obj_mask = torch.zeros(self.max_objects, dtype=torch.bool)
        obj_mask[n_obj:] = True

        lang_t, lang_mask = self._pad(self.lang_vocab.encode(sample["instruction"].lower().split()),
                                      self.max_lang_tokens, self.lang_vocab.pad_id)
        action_ids = ([self.action_vocab.start_id] + self.action_vocab.encode(sample["action_sequence"])
                      + [self.action_vocab.end_id])
        action_t, action_mask = self._pad(action_ids, self.max_action_len, self.action_vocab.pad_id)

        ref_idx = sample.get("reference_object_idx", -1)
        if ref_idx is None or ref_idx >= n_obj:
            ref_idx = -1

        return {
            "pose":         torch.tensor(frames, dtype=torch.float32),   # (T, K, 3)
            "objects":      torch.tensor(obj_cont, dtype=torch.float32),
            "obj_cat":      torch.tensor(obj_cat, dtype=torch.long),
            "obj_mask":     obj_mask,
            "lang_tokens":  lang_t,
            "lang_mask":    lang_mask,
            "target_idx":   torch.tensor(sample["target_object_idx"], dtype=torch.long),
            "ref_idx":      torch.tensor(ref_idx, dtype=torch.long),
            "action_input": action_t,
            "action_mask":  action_mask,
            "complexity":   torch.tensor(int(sample.get("complexity", 0)), dtype=torch.long),
            "index":        torch.tensor(idx, dtype=torch.long),
        }


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Pads the gesture dimension so single (T=1) and two-gesture (T=2) samples
    stack into (B, T_max, K, 3); pose_mask (B, T_max) is True for padded frames.
    """
    lengths = [item["pose"].shape[0] for item in batch]
    T_max = max(lengths)
    result = {k: torch.stack([item[k] for item in batch]) for k in batch[0] if k != "pose"}
    result["pose"] = torch.stack([F.pad(item["pose"], (0, 0, 0, 0, 0, T_max - T))
                                  for item, T in zip(batch, lengths)])
    result["pose_mask"] = torch.arange(T_max)[None, :] >= torch.tensor(lengths)[:, None]
    return result
