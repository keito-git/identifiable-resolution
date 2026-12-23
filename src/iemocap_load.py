"""Load IEMOCAP per-evaluator categorical labels in dialogue order.

Layout (checked on Session1 of IEMOCAP_full_release):
  SessionX/dialog/EmoEvaluation/Categorical/<dialog>_e<k>_cat.txt
      one file per evaluator k and dialogue; lines
      "<utt_id> :Label; :Label2; (free text)"
  SessionX/dialog/lab/SesXX_{F,M}/<dialog>.lab
      "start end utt_id" per utterance of that speaker ('d' rows are skipped)
Utterances are ordered by start time. Speaker = 'F' or 'M' from the utt id
(the letter before the 3-digit index).

Label mapping to EMO = [neutral, joy, sadness, fear, anger, surprise, disgust]:
  Neutral state -> neutral; Happiness, Excited -> joy; Sadness; Fear; Anger;
  Surprise; Disgust; Frustration -> anger (FRUSTRATION='anger') or dropped
  (FRUSTRATION='drop'); Other -> dropped.
A multi-label answer is split evenly. An evaluator whose answer has no
mappable label gives no vector for that utterance.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

EMO = ["neutral", "joy", "sadness", "fear", "anger", "surprise", "disgust"]
K = 7
BASE_MAP = {"neutral state": "neutral", "neutral": "neutral", "happiness": "joy",
            "excited": "joy", "sadness": "sadness", "fear": "fear", "anger": "anger",
            "surprise": "surprise", "disgust": "disgust"}


def parse_labels(rest: str, frustration: str):
    rest = rest.split("(")[0]
    labs = [x.strip(" :\t").lower() for x in rest.split(";")]
    out = []
    for lab in labs:
        if not lab:
            continue
        if lab == "frustration":
            if frustration == "anger":
                out.append("anger")
            continue
        if lab in BASE_MAP:
            out.append(BASE_MAP[lab])
    return out


def load_iemocap(root: Path, frustration: str = "anger"):
    """Return list of dicts: name, kind ('impro'/'script'), session, utt ids,
    speakers (array), V (evaluators x T x K, NaN where missing), evaluators."""
    dialogs = []
    for cat_dir in sorted(root.glob("Session*/dialog/EmoEvaluation/Categorical")):
        sess = cat_dir.parts[-4]
        lab_root = cat_dir.parent.parent / "lab"
        files = sorted(cat_dir.glob("*_cat.txt"))
        by_dialog = {}
        for f in files:
            m = re.match(r"(.+)_(e\d+)_cat\.txt$", f.name)
            if m:
                by_dialog.setdefault(m.group(1), []).append((m.group(2), f))
        for dname, evs in sorted(by_dialog.items()):
            times = {}
            for lab in lab_root.glob(f"*/{dname}.lab"):
                for line in lab.read_text(errors="ignore").splitlines():
                    parts = line.split()
                    if len(parts) == 3 and parts[2] != "d":
                        times[parts[2]] = float(parts[0])
            if not times:
                continue
            utts = sorted(times, key=times.get)
            idx = {u: i for i, u in enumerate(utts)}
            V = np.full((len(evs), len(utts), K), np.nan)
            for e, (ev, f) in enumerate(sorted(evs)):
                for line in f.read_text(errors="ignore").splitlines():
                    if " " not in line:
                        continue
                    uid, rest = line.split(" ", 1)
                    if uid not in idx:
                        continue
                    labs = parse_labels(rest, frustration)
                    if labs:
                        v = np.zeros(K)
                        for lab in labs:
                            v[EMO.index(lab)] += 1.0 / len(labs)
                        V[e, idx[uid]] = v
            spk = np.array([re.search(r"_([FM])\d{3}$", u).group(1) if re.search(r"_([FM])\d{3}$", u) else "?" for u in utts])
            dialogs.append(dict(name=dname, session=sess,
                                kind="impro" if "impro" in dname else "script",
                                utts=utts, spk=spk, V=V, evaluators=[ev for ev, _ in sorted(evs)]))
    return dialogs
