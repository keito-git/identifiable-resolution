"""Run the pilot-A analyses at the turn level (one unit per speaker run).

M3ED and EmotionPush split one speaker turn into several 'utterances'
(M3ED: 9,082 turns -> 24,449 utterances, Zhao et al. 2022, Sec. 3). Adjacent
same-speaker pairs are then fragments of one sentence. Here each maximal run
of consecutive utterances by the same speaker is reduced to one unit:
  turnfirst: the first utterance of the run (rater counts kept as they are)
  turnlast:  the last utterance of the run
Usage: python pilot_A_turnlevel.py <script> <corpus> <first|last> [...]
  script in {base, within, far, profile}
Output files get the suffix __turn{first,last}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_static_vs_temporal as base  # noqa: E402

_orig_load = base.load


def load_turn(name: str):
    corpus, mode = name.split("__turn")
    out = []
    for c, spk, keep in _orig_load(corpus):
        T = len(spk)
        start = np.r_[True, spk[1:] != spk[:-1]]
        end = np.r_[spk[1:] != spk[:-1], True]
        idx = np.where(start if mode == "first" else end)[0]
        out.append((c[idx], spk[idx], keep[idx]))
    return out


base.load = load_turn

if __name__ == "__main__":
    script, corpus, mode = sys.argv[1:4]
    name = f"{corpus}__turn{mode}"
    if script == "base":
        base.run(name)
    else:
        mod = {"within": "pilot_A_within_dialog_null", "far": "pilot_A_far_pair_null",
               "profile": "pilot_A_lag_profile"}[script]
        m = __import__(mod)
        m.load = load_turn
        m.run(name)
