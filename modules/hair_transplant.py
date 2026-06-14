"""Source-hairstyle transplant for face swaps.

The face swapper (inswapper_128) only replaces the facial region inside an
ellipse — it never touches hair. This module adds the source person's hair
on top of the swapped frame:

  1. A BiSeNet face-parsing ONNX model segments the hair (class 17) in the
     SOURCE image. This is done once per source and cached.
  2. Per target frame, a similarity transform is estimated from the source
     face's 5 keypoints to the target face's 5 keypoints. That transform is
     used to warp the extracted source hair onto the target head.
  3. The warped hair is alpha-blended over the swapped frame.

Limitations (inherent to a 2D, keypoint-driven approach):
  * Best on roughly frontal, similar-scale heads. It slides/jitters with head
    motion and breaks down in profile (hair depends on 3D skull pose, which a
    2D face affine only approximates).
  * The target's own hair is NOT removed, so target hair extending beyond the
    source silhouette can still show.

The parsing model is optional: if models/face_parsing_resnet34.onnx is absent
or fails to load, hair transplant silently no-ops and the normal swap is shown.
"""

import os
import platform
import threading
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

import modules.globals

# BiSeNet / CelebAMask-HQ class index for hair.
HAIR_CLASS = 17

# ImageNet normalization used by the yakhyo/face-parsing models.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_INPUT_SIZE = 512

_MODEL_FILENAME = "face_parsing_resnet34.onnx"

_parser: Optional[ort.InferenceSession] = None
_parser_input_name: Optional[str] = None
_parser_failed = False
_parser_lock = threading.Lock()

# Cache extracted source hair keyed by source path + mtime, so re-selecting the
# same source is free and editing the file invalidates the cache.
_source_cache: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray]] = {}

# One-shot diagnostics so the console explains a "no hair" result without
# spamming every frame.
_logged: Dict[str, bool] = {}


def _log_once(key: str, msg: str) -> None:
    if not _logged.get(key):
        _logged[key] = True
        print(msg, flush=True)


def _models_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def get_parser() -> Optional[ort.InferenceSession]:
    """Lazily load the face-parsing ONNX session, or None if unavailable."""
    global _parser, _parser_input_name, _parser_failed
    if _parser is not None or _parser_failed:
        return _parser
    with _parser_lock:
        if _parser is not None or _parser_failed:
            return _parser
        model_path = os.path.join(_models_dir(), _MODEL_FILENAME)
        if not os.path.exists(model_path):
            print(
                f"[hair] parsing model not found: {model_path} — hair transplant "
                f"disabled. Download resnet34.onnx from "
                f"github.com/yakhyo/face-parsing releases into models/.",
                flush=True,
            )
            _parser_failed = True
            return None
        try:
            providers = _select_providers()
            _parser = ort.InferenceSession(model_path, providers=providers)
            _parser_input_name = _parser.get_inputs()[0].name
            print(f"[hair] parsing model loaded ({providers[0]}).", flush=True)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            print(f"[hair] failed to load parsing model: {exc}", flush=True)
            _parser_failed = True
            _parser = None
    return _parser


def _select_providers():
    """Mirror the swapper's provider choice, always with CPU fallback."""
    configured = list(getattr(modules.globals, "execution_providers", []) or [])
    providers = []
    is_apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    for p in configured:
        if p == "CoreMLExecutionProvider" and is_apple:
            providers.append((
                "CoreMLExecutionProvider",
                {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"},
            ))
        else:
            providers.append(p)
    if "CPUExecutionProvider" not in configured:
        providers.append("CPUExecutionProvider")
    return providers or ["CPUExecutionProvider"]


def _parse_hair_mask(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Return a float32 [0,1] hair mask at the image's resolution, or None."""
    parser = get_parser()
    if parser is None:
        return None
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_AREA)
    norm = (resized.astype(np.float32) / 255.0 - _MEAN) / _STD
    blob = np.transpose(norm, (2, 0, 1))[None]  # NCHW
    logits = parser.run(None, {_parser_input_name: blob})[0][0]  # (19, 512, 512)
    labels = np.argmax(logits, axis=0).astype(np.uint8)  # (512, 512)
    hair = (labels == HAIR_CLASS).astype(np.float32)
    coverage = 100.0 * hair.mean()
    _log_once(
        "coverage",
        f"[hair] source hair coverage: {coverage:.1f}% of the image "
        f"(class 17). If ~0%, the source has little/no visible hair or the "
        f"face is cropped too tightly.",
    )
    if hair.sum() == 0:
        return None
    return cv2.resize(hair, (w, h), interpolation=cv2.INTER_LINEAR)


def _extract_source_hair(source_bgr: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Segment hair in the source image; return (bgr, alpha[0,1]) or None."""
    mask = _parse_hair_mask(source_bgr)
    if mask is None:
        return None
    # Light feather so the warped edge fuses instead of cutting hard.
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=2)
    return source_bgr, mask


def get_source_hair(
    source_path: str, source_bgr: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Cached source-hair extraction keyed by path + mtime."""
    try:
        key = (source_path, os.path.getmtime(source_path))
    except OSError:
        key = (source_path, 0.0)
    if key in _source_cache:
        return _source_cache[key]
    result = _extract_source_hair(source_bgr)
    _source_cache[key] = result  # cache None too, to avoid re-parsing a hairless source
    return result


def apply_hair(
    frame: np.ndarray,
    source_path: str,
    source_bgr: np.ndarray,
    source_face,
    target_face,
) -> np.ndarray:
    """Composite the source person's hair onto an already-swapped frame.

    No-ops (returns frame unchanged) if the model is missing, the source has no
    detectable hair, keypoints are unavailable, or the transform can't be found.
    """
    if source_bgr is None or source_face is None or target_face is None:
        return frame
    src_kps = getattr(source_face, "kps", None)
    dst_kps = getattr(target_face, "kps", None)
    if src_kps is None or dst_kps is None:
        return frame

    extracted = get_source_hair(source_path, source_bgr)
    if extracted is None:
        _log_once(
            "no_hair",
            "[hair] no hair found in the source image — nothing to transplant. "
            "Use a source photo with visible hair (not a tight face crop).",
        )
        return frame
    hair_bgr, hair_alpha = extracted

    M, _ = cv2.estimateAffinePartial2D(
        np.asarray(src_kps, dtype=np.float32),
        np.asarray(dst_kps, dtype=np.float32),
        method=cv2.LMEDS,
    )
    if M is None:
        _log_once("no_transform", "[hair] could not align source hair to target.")
        return frame
    _log_once("active", "[hair] hair transplant active — compositing source hair.")

    h, w = frame.shape[:2]
    warped_bgr = cv2.warpAffine(hair_bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                                borderValue=(0, 0, 0))
    warped_alpha = cv2.warpAffine(hair_alpha, M, (w, h), flags=cv2.INTER_LINEAR,
                                  borderValue=0)

    opacity = float(getattr(modules.globals, "hair_opacity", 1.0))
    opacity = max(0.0, min(1.0, opacity))
    if opacity <= 0.0:
        return frame
    a = np.clip(warped_alpha * opacity, 0.0, 1.0)[:, :, None]

    out = frame.astype(np.float32) * (1.0 - a) + warped_bgr.astype(np.float32) * a
    return out.astype(np.uint8)
