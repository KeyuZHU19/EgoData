#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egohand.caption import (  # noqa: E402
    _clean_objects, _clean_str, _compose_sentence, _template_sentence,
)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

def clean_sem(sem: dict) -> dict:
    if not isinstance(sem, dict):
        return {}
    sem = {str(k).strip(): v for k, v in sem.items()}
    if "objects" in sem:
        sem["objects"] = _clean_objects(sem["objects"])
    for k in ("scene", "task", "action", "interaction"):
        if isinstance(sem.get(k), str):
            sem[k] = _clean_str(sem[k])
    return sem

def fix_file(path: str) -> int:
    a = json.load(open(path, encoding="utf-8"))
    changed = 0

    s = a.get("summary", {})
    if "objects" in s:
        s["objects"] = _clean_objects(s["objects"])
    for k in ("scene", "task", "action", "interaction"):
        if isinstance(s.get(k), str):
            s[k] = _clean_str(s[k])

    for act in a.get("segmentation", {}).get("activities", []):
        sem = clean_sem(act.get("semantic", {}))
        act["semantic"] = sem
        grounded = act.get("grounded", {})
        if sem and (sem.get("task") or sem.get("action")):
            new = _compose_sentence(sem, grounded, lang="zh")
        else:
            new = _template_sentence(grounded, lang="zh") if grounded else act.get("description", "")
        if new and new != act.get("description"):
            act["description"] = new
            changed += 1

    json.dump(a, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return changed

if __name__ == "__main__":
    for p in sorted(glob.glob(os.path.join(OUT, "*", "annotation.json"))):
        n = fix_file(p)
        print(f"{os.path.basename(os.path.dirname(p))}: cleaned + recomposed {n} descriptions")
