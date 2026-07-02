from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import numpy as np

from .config import Config
from .hands import HandTrack
from .signals import Signals, STATE_VERB, STATE_NAMES, GRASP, RELEASE, TRANSPORT, MANIPULATE, REACH
from .segment import SegmentTree, Segment
from .io_utils import read_frame_at

_ZH = {
    "both": "双手", "left": "左手", "right": "右手",
    "transport": "在工作区间搬运物体", "inplace": "进行原位操作",
    "reach": "伸向物体", "manip": "操作物体",
}
_STATE_VERB_ZH = {REACH: "伸向", GRASP: "抓取", TRANSPORT: "搬运",
                  MANIPULATE: "操作", RELEASE: "放下"}

def _hands_phrase(stats: dict, lang: str = "en") -> str:
    if lang == "zh":
        if stats.get("bimanual"):
            return _ZH["both"]
        return _ZH["left"] if stats.get("dominant_hand", 0) == 0 else _ZH["right"]
    if stats.get("bimanual"):
        return "both hands"
    return "the left hand" if stats.get("dominant_hand", 0) == 0 else "the right hand"

def _motion_phrase(stats: dict, lang: str = "en") -> str:
    sh = stats.get("state_hist", {})
    total = max(1, sum(sh.values()))
    t, m, r = sh.get("transport", 0), sh.get("manipulate", 0), sh.get("reach", 0)
    if lang == "zh":
        if t / total > 0.45:
            return _ZH["transport"]
        if m / total > 0.4:
            return _ZH["inplace"]
        if r / total > 0.45:
            return _ZH["reach"]
        return _ZH["manip"]
    if t / total > 0.45:
        return "moving objects across the workspace"
    if m / total > 0.4:
        return "performing in-place manipulation"
    if r / total > 0.45:
        return "reaching toward objects"
    return "manipulating objects"

def _grounded_fields(seg: Segment, lang: str = "en") -> dict:
    s = seg.stats
    return {
        "hands": _hands_phrase(s, lang),
        "bimanual": bool(s.get("bimanual", False)),
        "grasp_events": int(s.get("n_grasp", 0)),
        "release_events": int(s.get("n_release", 0)),
        "motion_type": _motion_phrase(s, lang),
        "duration_s": round(seg.dur_s, 2),
        "primitive_sequence": None,   # filled by orchestrator from primitives
    }

def primitive_phrase(state_id: int, obj: Optional[str] = None, lang: str = "en") -> str:
    if lang == "zh":
        verb = _STATE_VERB_ZH.get(state_id, "动作")
        return f"{verb}{obj}" if (obj and state_id in _STATE_VERB_ZH) else verb
    verb = STATE_VERB.get(state_id, "act")
    if state_id in (GRASP, RELEASE, TRANSPORT, MANIPULATE, REACH) and obj:
        return f"{verb} {obj}"
    return verb

_VLM_SCHEMA_HINT = (
    "Return STRICT JSON with keys: "
    '{"scene": str, "task": str, "action": str, "objects": [str], '
    '"interaction": str}. '
    "scene = the environment; task = the overall sub-task in a few words; "
    "action = the main hand action as a short verb phrase; objects = key objects "
    "the hands interact with; interaction = how the hands relate to the objects. "
    "Be concise and only describe what is visible. No extra text."
)

_VLM_SCHEMA_HINT_ZH = (
    "只输出严格 JSON，键用英文：{\"scene\": str, \"task\": str, \"action\": str, "
    "\"objects\": [str], \"interaction\": str}，但所有取值用简体中文。"
    "scene=环境场景；task=该子任务（几个字）；action=主要手部动作短语；"
    "objects=手交互的关键物体；interaction=手与物体的关系。"
    "只描述可见内容，简洁，不要输出多余文字。"
)

def _schema_hint(cfg) -> str:
    return _VLM_SCHEMA_HINT_ZH if cfg.caption.language == "zh" else _VLM_SCHEMA_HINT

class QwenCaptioner:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        self.torch = torch
        dtype = torch.float16
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg.caption.model_id, torch_dtype=dtype, device_map=cfg.caption.device,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(cfg.caption.model_id)

    def _run(self, frames: List[np.ndarray], prompt: str, max_new_tokens: int = 0) -> str:
        from qwen_vl_utils import process_vision_info
        import cv2
        from PIL import Image
        content = []
        for fr in frames:
            h, w = fr.shape[:2]
            s = 512.0 / max(h, w)
            if s < 1.0:
                fr = cv2.resize(fr, (int(w * s), int(h * s)))
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            content.append({"type": "image", "image": Image.fromarray(rgb)})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                padding=True, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens or self.cfg.caption.max_new_tokens,
                                      do_sample=False, repetition_penalty=1.05,
                                      no_repeat_ngram_size=3)
        trimmed = out[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def describe_segment(self, frames: List[np.ndarray], context: str = "") -> dict:
        prompt = (context + "\n" + _schema_hint(self.cfg)) if context else _schema_hint(self.cfg)
        return _parse_json(self._run(frames, prompt))

    def summarize_video(self, frames: List[np.ndarray]) -> dict:
        if self.cfg.caption.language == "zh":
            prompt = ("这些帧采样自同一段第一视角操作视频。请描述环境与整体活动。"
                      + _VLM_SCHEMA_HINT_ZH)
        else:
            prompt = ("These frames are sampled from one first-person manipulation video. "
                      "Describe the environment and the overall activity. " + _VLM_SCHEMA_HINT)
        return _parse_json(self._run(frames, prompt))

    def summarize_recursive(self, frames: List[np.ndarray], subtasks: List[str]) -> dict:
        bullets = "\n".join(f"- {s}" for s in subtasks[:20])
        if self.cfg.caption.language == "zh":
            prompt = ("以下是同一段第一视角视频按时间顺序的子任务描述：\n" + bullets +
                      "\n请结合这些帧与上述子任务，概括整段视频的整体任务与目标。"
                      + _VLM_SCHEMA_HINT_ZH)
        else:
            prompt = ("Ordered sub-task descriptions of one egocentric video:\n" + bullets +
                      "\nUsing these and the frames, summarize the overall task and goal. "
                      + _VLM_SCHEMA_HINT)
        return _parse_json(self._run(frames, prompt, max_new_tokens=220))

def _clean_str(s) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    s = re.sub(r'[{}\[\]"]', "", s).strip()
    s = re.sub(r"\s+", " ", s)
    if re.search(r"\\u[0-9a-fA-F]{2,4}", s) or re.match(r"^u[0-9a-fA-F]{4}", s):
        return ""
    if len(s) >= 8:
        word = len(re.findall(r"[0-9A-Za-z一-鿿]", s))
        if word / len(s) < 0.35:
            return ""
    return s

def _clean_objects(objs) -> list:
    if isinstance(objs, str):
        objs = [objs]
    if not isinstance(objs, (list, tuple)):
        return []
    out = []
    for o in objs:
        if isinstance(o, dict):
            o = o.get("name") or o.get("type") or o.get("object") or ""
        elif isinstance(o, str) and ("name" in o or "type" in o):
            m = re.search(r'(?:name|type)"?\s*:\s*"?([^"{}\n,]+)', o)
            o = m.group(1) if m else o
        c = _clean_str(o)
        if c and len(c) <= 20 and c not in out:
            out.append(c)
    return out

def _sanitize(d: dict) -> dict:
    """Clean object list + free-text fields of a parsed caption dict in place."""
    if "objects" in d:
        d["objects"] = _clean_objects(d["objects"])
    for k in ("scene", "task", "action", "interaction"):
        if isinstance(d.get(k), str):
            d[k] = _clean_str(d[k])
    return d

def _parse_json(raw: str) -> dict:
    import ast
    s = raw.replace('\\"', '"')
    s = re.sub(r"```(?:json)?", "", s).strip()
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        blob = m.group(0)
        d = None
        try:
            d = json.loads(blob)
        except Exception:
            try:
                d = ast.literal_eval(blob)      # tolerates single quotes
            except Exception:
                d = None
        if isinstance(d, dict):
            out = {}
            for k, v in d.items():
                kk = re.sub(r"^[\W_]+", "", str(k)).strip()
                out[kk] = v
            return _sanitize(out)
    salv = {}
    for key in ("scene", "task", "action", "interaction"):
        mm = re.search(rf'\\?"?{key}\\?"?\s*:\s*\\?"([^"\\]+)', s)
        if mm:
            salv[key] = mm.group(1)
    om = re.search(r'objects\\?"?\s*:\s*\[([^\]]*)', s)
    if om:
        salv["objects"] = [x.strip().strip('"\\ ') for x in om.group(1).split(",")
                           if x.strip().strip('"\\ ')]
    if salv.get("task") or salv.get("action") or salv.get("scene"):
        salv.setdefault("objects", [])
        return _sanitize(salv)
    return {"scene": "", "task": "", "action": "", "objects": [], "interaction": s[:200]}

def _sample_frames(video_path: str, seg: Segment, k: int) -> List[np.ndarray]:
    ts = np.linspace(seg.start_s, seg.end_s, k + 2)[1:-1]
    out = []
    for t in ts:
        fr = read_frame_at(video_path, float(t))
        if fr is not None:
            out.append(fr)
    return out

def build_captioner(cfg: Config):
    backend = cfg.caption.backend
    if backend in ("none", "template"):
        return None
    try:
        return QwenCaptioner(cfg)
    except Exception as e:  # noqa
        if backend == "qwen":
            raise
        print(f"[caption] VLM unavailable ({type(e).__name__}: {e}); "
              "falling back to kinematics template.")
        return None

def describe(video_path: str, track: HandTrack, sig: Signals, tree: SegmentTree,
             cfg: Config, captioner=None) -> dict:
    """Return a multi-granularity description dict and annotate segments in place."""
    result = {"video_summary": {}, "granularities": ["video", "activity", "primitive"],
              "recursive": True}
    lang = cfg.caption.language

    subtask_texts = []
    for a in tree.activities:
        grounded = _grounded_fields(a, lang)
        seq = [STATE_NAMES[int(p_state)] for p_state in _primitive_states(tree, a)]
        grounded["primitive_sequence"] = _collapse(seq)
        cap = {"grounded": grounded}
        if captioner is not None and a.valid:
            frames = _sample_frames(video_path, a, cfg.caption.frames_per_segment)
            if frames:
                try:
                    sem = captioner.describe_segment(frames)
                except Exception as e:
                    sem = {"interaction": f"(vlm error: {e})"}
                cap["semantic"] = sem
                cap["text"] = _compose_sentence(sem, grounded, lang)
        if "text" not in cap:
            cap["text"] = _template_sentence(grounded, lang)
        a.stats["caption"] = cap
        if a.valid:
            subtask_texts.append(cap.get("semantic", {}).get("task") or cap["text"])

    summary_grounded = {
        "n_scenes": len(tree.scenes),
        "n_valid_activities": len(tree.valid_activities()),
        "duration_s": round(float(sig.times[-1]), 1) if sig.n else 0.0,
        "subtasks": subtask_texts,
    }
    if captioner is not None:
        frs = [fr for fr in (read_frame_at(video_path, float(t))
               for t in np.linspace(0, float(sig.times[-1]) if sig.n else 1.0, 5)) if fr is not None]
        try:
            vlm = (captioner.summarize_recursive(frs, subtask_texts)
                   if subtask_texts else captioner.summarize_video(frs))
        except Exception as e:
            vlm = {"interaction": f"(vlm error: {e})"}
        summary_grounded.update(vlm)
    result["video_summary"] = summary_grounded

    for p in tree.primitives:
        obj = None
        parent = tree.activities[p.parent] if p.parent is not None else None
        if parent is not None:
            sem = parent.stats.get("caption", {}).get("semantic", {})
            objs = sem.get("objects") or []
            obj = objs[0] if objs else None
        p.stats["phrase"] = primitive_phrase(_state_id(p.label), obj, lang)

    return result

def _state_id(name: str) -> int:
    for k, v in STATE_NAMES.items():
        if v == name:
            return k
    return 0

def _primitive_states(tree: SegmentTree, a: Segment) -> List[int]:
    return [_state_id(tree.primitives[c].label) for c in a.children]

def _collapse(seq: List[str]) -> List[str]:
    out = []
    for s in seq:
        if not out or out[-1] != s:
            out.append(s)
    return out

def _objs_str(sem: dict) -> str:
    o = sem.get("objects") or []
    if isinstance(o, str):
        o = [o]
    return "、".join(str(x) for x in o[:3])

def _compose_sentence(sem: dict, grounded: dict, lang: str = "en") -> str:
    task = sem.get("task") or sem.get("action") or ("操作物体" if lang == "zh" else "manipulate objects")
    scene = sem.get("scene", "")
    hands = grounded["hands"]
    objs = _objs_str(sem)
    if lang == "zh":
        s = f"在{scene}，" if scene else ""
        s += f"{hands}{task}"
        if objs:
            s += f"（{objs}）"
        s += f"——{grounded['motion_type']}，{grounded['grasp_events']} 次抓取，共 {grounded['duration_s']} 秒。"
        return s
    parts = []
    if scene:
        parts.append(f"In {scene},")
    parts.append(f"{hands} {task}")
    if objs:
        parts.append(f"({objs})")
    parts.append(f"— {grounded['motion_type']}, "
                 f"{grounded['grasp_events']} grasp(s) over {grounded['duration_s']}s.")
    return " ".join(parts)

def _template_sentence(grounded: dict, lang: str = "en") -> str:
    seq = " → ".join(grounded["primitive_sequence"])
    if lang == "zh":
        return (f"{grounded['hands']}{grounded['motion_type']}，"
                f"{grounded['grasp_events']} 次抓取、{grounded['release_events']} 次放下，"
                f"共 {grounded['duration_s']} 秒（动作序列：{seq}）。")
    return (f"{grounded['hands'].capitalize()} {grounded['motion_type']} "
            f"with {grounded['grasp_events']} grasp(s) and "
            f"{grounded['release_events']} release(s) over {grounded['duration_s']}s "
            f"(primitives: {seq}).")
