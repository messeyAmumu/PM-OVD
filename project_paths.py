"""Resources live beside the three code repositories, not inside them."""
import os
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RESOURCE_ROOT=Path(os.environ.get("OVD_RESOURCE_ROOT",str(ROOT.parent/"resources"))).expanduser()
def resource(kind,name):
 override=os.environ.get("PAPER2_"+kind.upper()+"_DIR")
 if override:return str(Path(override).expanduser()/name)
 base={"assets":RESOURCE_ROOT/"PM-OVD/assets",
       "pretrained":RESOURCE_ROOT/"PM-OVD/assets/pretrained",
       "checkpoints":RESOURCE_ROOT/"PM-OVD/assets/ckpt",
       "ow_labels":RESOURCE_ROOT/"PM-OVD/assets/ow_labels"}
 path=base.get(kind,RESOURCE_ROOT/"PM-OVD"/kind)/name
 index=RESOURCE_ROOT/"resource_aliases.json"
 aliases=json.loads(index.read_text()) if index.is_file() else {}
 key=path.relative_to(RESOURCE_ROOT).as_posix()
 return str(RESOURCE_ROOT/aliases[key] if key in aliases else (RESOURCE_ROOT/"PM-OVD"/name))
def data_root():
 override=os.environ.get("PAPER2_DATA_ROOT") or os.environ.get("OVD_DATA_ROOT")
 if override:return str(Path(override).expanduser())
 local=ROOT.parent/"data/coco"
 return str(local if local.exists() else Path("/home/coco"))
