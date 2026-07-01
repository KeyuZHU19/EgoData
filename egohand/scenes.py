from __future__ import annotations

from typing import List, Optional

import numpy as np

from .config import Config

class SceneEmbedder:
    _model = None
    _proc = None

    @classmethod
    def _load(cls, model_id: str, device: str):
        if cls._model is None:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            cls._model = CLIPModel.from_pretrained(model_id, use_safetensors=True).to(device).eval().half()
            cls._proc = CLIPProcessor.from_pretrained(model_id)
            cls._torch = torch
        return cls._model, cls._proc

    @classmethod
    def embed(cls, frames_rgb, model_id: str, device: str) -> np.ndarray:
        model, proc = cls._load(model_id, device)
        torch = cls._torch
        out = []
        for b in range(0, len(frames_rgb), 128):
            inp = proc(images=frames_rgb[b:b + 128], return_tensors="pt").to(device)
            with torch.no_grad():
                e = model.get_image_features(pixel_values=inp["pixel_values"].half())
                if not torch.is_tensor(e):
                    e = e.pooler_output
            out.append(e.float().cpu().numpy())
        emb = np.concatenate(out)
        return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)

def scene_boundaries(video_path: str, sample_times: np.ndarray, cfg: Config) -> Optional[List[int]]:
    """Return scene-boundary indices on the sampled-frame timeline, or None on failure."""
    import cv2
    try:
        import ruptures as rpt
    except Exception:
        return None
    sc = cfg.segment
    try:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(1, int(round(fps / max(sc.scene_embed_fps, 0.1))))
        frames, etimes = [], []
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % stride == 0:
                frames.append(cv2.cvtColor(cv2.resize(fr, (224, 224)), cv2.COLOR_BGR2RGB))
                etimes.append(i / fps)
            i += 1
        cap.release()
        if len(frames) < 4:
            return None
        emb = SceneEmbedder.embed(frames, sc.scene_model, cfg.caption.device)
        etimes = np.asarray(etimes)
        min_size = max(2, int(round(sc.scene_min_len_s * sc.scene_embed_fps)))
        algo = rpt.KernelCPD(kernel="rbf", min_size=min_size).fit(emb)
        bkps = algo.predict(pen=sc.scene_cpd_penalty)     # indices into emb (ends with len)
        N = len(sample_times)
        bounds = [0]
        for k in bkps[:-1]:
            tb = float(etimes[min(k, len(etimes) - 1)])
            si = int(np.searchsorted(sample_times, tb))
            if 0 < si < N and si - bounds[-1] >= 1:
                bounds.append(si)
        bounds.append(N)
        return sorted(set(bounds))
    except Exception:
        return None
