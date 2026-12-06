"""
Laster nøyaktig de samme 6 videokildene (3 AI-naturvideoer + 3 prosedyrelle testscener)
fra C:/dev/delta_huffman_video_natur slik at 8/16/32/64-bit eksperimentene er 100 %
sammenlignbare med originalprosjektet.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Dict, List, Tuple

SOURCE_REPO = os.environ.get("DH_VIDEO_SOURCE_REPO", r"C:\dev\delta_huffman_video_natur")
_GEN_PATH = os.path.join(SOURCE_REPO, "video", "generator.py")

if not os.path.exists(_GEN_PATH):
    raise FileNotFoundError(
        f"Fant ikke videogenerator på {_GEN_PATH}. Sett DH_VIDEO_SOURCE_REPO ved behov."
    )

_spec = importlib.util.spec_from_file_location("_orig_video_generator", _GEN_PATH)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

SCENE_PRESETS: Dict[str, str] = dict(_mod.SCENE_PRESETS)
PRESET_KEYS: List[str] = [
    "natur_nordlys",
    "natur_fossefall",
    "natur_solnedgang",
    "dynamisk",
    "rolig",
    "stress",
]


def load_preset_frames(
    preset_key: str,
    num_frames: int = 88,
    width: int = 128,
    height: int = 96,
    channels: int = 3,
) -> Tuple[List[bytes], str]:
    """Returnerer (liste_av_rå_bildedata, kildenavn)."""
    src = _mod.create_preset_source(preset_key, width, height, channels)
    src.reset()
    frames: List[bytes] = []
    for _ in range(num_frames):
        fb, _label = src.next_frame()
        frames.append(fb)
    return frames, SCENE_PRESETS[preset_key]
