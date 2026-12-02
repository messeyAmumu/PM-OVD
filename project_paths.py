"""Portable resource locations, with existing server resources as fallbacks."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def resource(kind, name):
    env = os.environ.get("PAPER2_" + kind.upper() + "_DIR")
    local = Path(env).expanduser() / name if env else ROOT / kind / name
    if local.exists() or env:
        return str(local)
    legacy = {"pretrained": "/home/ov_dquo_logs/pretrained",
              "checkpoints": "/home/ov_dquo_logs/ckpt",
              "ow_labels": "/home/ov_dquo_logs/ow_labels"}
    fallback = Path(legacy.get(kind, str(ROOT / kind))) / name
    return str(fallback if fallback.exists() else local)

def data_root():
    override = os.environ.get("PAPER2_DATA_ROOT")
    if override:
        return str(Path(override).expanduser().resolve())
    local = ROOT / "data" / "coco"
    return str(local if local.exists() or not Path("/home/coco").exists() else Path("/home/coco"))
