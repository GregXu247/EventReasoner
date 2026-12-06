"""GRPO reward plugin (ms-swift external plugin) for EventReasoner-24K.

nimagenet_classname: the class name inside <answer>...</answer> is judged with the alias rule of
evaluation/score_nimagenet.py; reward 1 if correct, else 0 (identical to the evaluation criterion).

Usage: --external_plugins <this file> --reward_funcs nimagenet_classname

Environment variable NIMAGENET_REWARD=strict selects a stricter variant: the normalised reply must be
exactly equal to the ImageNet class name (the default also accepts a reply that contains the class
name on word boundaries).
"""
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Iterable, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "evaluation"))
import score_nimagenet as sn  # noqa: E402

if importlib.util.find_spec("swift") is None:
    class ORM:  # placeholder so the module can be imported without ms-swift
        pass

    orms = {}
else:
    try:
        from swift.rewards import ORM, orms
    except ImportError:  # older ms-swift
        from swift.plugin import ORM, orms

extract_answer = sn.extract_answer
_NAMES = {w: n.replace("_", " ") for w, n in json.load(open(sn.CLASS_INDEX)).values()}


def score_classname(completion: object, solution: object, wnid: object) -> float:
    aliases = {sn.norm(str(solution)), sn.norm(_NAMES.get(str(wnid), ""))} - {""}
    return 1.0 if sn.is_correct(extract_answer(completion), aliases) else 0.0


def score_classname_strict(completion: object, solution: object, wnid: object) -> float:
    name = sn.norm(_NAMES.get(str(wnid), ""))
    return 1.0 if name and sn.norm(extract_answer(completion)) == name else 0.0


class NImageNetClassnameReward(ORM):
    scorer = staticmethod(score_classname)

    def __call__(self, completions: Iterable[str], solution=None, wnid=None, **kwargs) -> List[float]:
        completions = list(completions)
        n = len(completions)
        sols = solution if isinstance(solution, (list, tuple)) else [solution] * n
        wnids = wnid if isinstance(wnid, (list, tuple)) else [wnid] * n
        rewards = []
        for c, s, w in zip(completions, sols, wnids):
            try:
                rewards.append(self.scorer(c, s, w))
            except Exception as exc:  # a single bad sample must not kill multi-GPU training
                print(f"[nimagenet_reward] scoring error {exc!r} tail={str(c)[-80:]!r}", flush=True)
                rewards.append(0.0)
        state = kwargs.get("trainer_state")
        if state is not None and rewards:
            print(f"[nimagenet_reward] step={state.global_step} n={n} mean={sum(rewards) / n:.4f}", flush=True)
        return rewards


class NImageNetStrictReward(NImageNetClassnameReward):
    scorer = staticmethod(score_classname_strict)


# Variant selection through the environment, so the launch command (--reward_funcs) stays unchanged.
_VARIANT = os.environ.get("NIMAGENET_REWARD", "")
assert _VARIANT in ("", "strict"), _VARIANT
print(f"[nimagenet_reward] variant={_VARIANT or 'classname'}", flush=True)
orms["nimagenet_classname"] = {"strict": NImageNetStrictReward}.get(_VARIANT, NImageNetClassnameReward)
