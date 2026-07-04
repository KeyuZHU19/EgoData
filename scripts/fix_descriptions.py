#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egohand.caption import _compose_sentence, _template_sentence  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

def norm(d):
    return {str(k).strip(): v for k, v in d.items()} if isinstance(d, dict) else d

def fix_file(path):
    a = json.load(open(path, encoding="utf-8"))
    a["summary"] = norm(a.get("summary", {}))
    changed = 0
    for act in a["segmentation"]["activities"]:
        sem = norm(act.get("semantic", {}))
        act["semantic"] = sem
        grounded = act.get("grounded", {})
        if sem and (sem.get("task") or sem.get("action")):
            new = _compose_sentence(sem, grounded)
        else:
            new = _template_sentence(grounded) if grounded else act.get("description", "")
        if new and new != act.get("description"):
            act["description"] = new
            changed += 1
    json.dump(a, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return changed

if __name__ == "__main__":
    for p in sorted(glob.glob(os.path.join(OUT, "*", "annotation.json"))):
        n = fix_file(p)
        print(f"{os.path.basename(os.path.dirname(p))}: recomposed {n} descriptions")
