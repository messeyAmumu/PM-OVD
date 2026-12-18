"""Four-backbone detection, full evaluation and detector-training entry points."""
import argparse
import json
import os
from pathlib import Path
import sys
from project_paths import resource, data_root

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
PRESETS = {
    "rn50": ("OV_COCO/PM-OVD_RN50.py", "PM-OVD_RN50_COCO.pth"),
    "rn50x4": ("OV_COCO/PM-OVD_RN50x4.py", "PM-OVD_RN50x4_COCO.pth"),
    "vitb16": ("OV_LVIS/PM-OVD_ViTB16.py", "PM-OVD_ViT-B16_LVIS.pth"),
    "vitl14": ("OV_LVIS/PM-OVD_ViTL14.py", "PM-OVD_ViT-L14_LVIS.pth"),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["detect", "evaluate", "train", "transfer"])
    p.add_argument("--backbone", required=True, choices=PRESETS)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--target", choices=["coco", "objects365"])
    p.add_argument("--annotation", type=Path)
    p.add_argument("--images-dir", type=Path)
    p.add_argument("--prompt-key-init", type=str, default=None)
    p.add_argument("--prompt-key-path", type=str, default=None)
    p.add_argument("--visual-prompt-path", type=str, default=None)
    p.add_argument("--num-workers", type=int, default=0, help="Transfer data-loader workers")
    p.add_argument("--max-size", type=int, default=896, help="Transfer canvas size")
    p.add_argument("--limit", type=int, help="Transfer diagnostic subset only")
    p.add_argument("--image", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--pool-size", type=int, default=8)
    p.add_argument("--topk", type=int, default=50, help="CGIM tokens per category per region (default: 50)")
    p.add_argument("--data-root", type=Path, default='/home/coco')
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--pseudo-box", default=None)
    p.add_argument("--dry-run", action="store_true", help="Print a training command without launching training")
    p.add_argument("--intra-region", action=argparse.BooleanOptionalAction, default=None)
    args = p.parse_args()
    if args.topk < 1:
        p.error("--topk must be a positive integer")
    if args.limit is not None and args.mode != "transfer":
        p.error("--limit is supported only for transfer")
    return args


def main():
    cli = parse_args()
    if cli.mode == "transfer":
        from transfer import run
        return run(cli)
    if cli.data_root:
        os.environ["PAPER2_DATA_ROOT"] = str(cli.data_root.expanduser().resolve())
    cfg_rel, filename = PRESETS[cli.backbone]
    checkpoint = cli.checkpoint or resource("checkpoints", filename)
    output = cli.output or ROOT / "outputs" / (cli.mode + "_" + cli.backbone)
    output.mkdir(parents=True, exist_ok=True)
    config = ROOT / "config" / cfg_rel
    intra = cli.intra_region if cli.intra_region is not None else cli.backbone in ("rn50", "rn50x4")
    if cli.mode in ("train", "evaluate"):
        command = [sys.executable, str(ROOT / "main.py"), "--config_file", str(config),
                   "--output_dir", str(output), "--resume", checkpoint,
                   "--device", cli.device, "--intra-region" if intra else "--no-intra-region",
                   "--topk", str(cli.topk),
                   "--options", "batch_size=" + str(cli.batch_size)]
        if cli.mode == "evaluate":
            command.insert(2, "--eval")
        if cli.backbone in ("rn50", "rn50x4"):
            # key = "routing_keys_k8.pt" if cli.backbone == "rn50" else "routing_keys_k8_x4.pt"
            command[command.index("--options"):command.index("--options")] = ["--pool_size", str(cli.pool_size)]

        if cli.prompt_key_init is not None:
            pos = command.index("--options")
            command[pos:pos] = [
                "--prompt_key_init", cli.prompt_key_init,
            ]
                    
        for name in ("visual_prompt_path", "prompt_key_path"):
            value = getattr(cli, name)
            if value is not None:
                pos = command.index("--options")
                command[pos:pos] = ["--" + name, value]
            
        if cli.pseudo_box is not None:
            command.append("pseudo_box=" + cli.pseudo_box)
        # Validate parser/config compatibility without building a dataset or training.
        import main as training
        from util.slconfig import SLConfig
        parsed = training.get_args_parser().parse_args(command[2:])
        config_keys = set(SLConfig.fromfile(str(config))._cfg_dict.to_dict())
        collisions = config_keys.intersection(vars(parsed))
        if collisions:
            raise ValueError("Config/CLI collisions: " + str(sorted(collisions)))
        print("Training command:", " ".join(command), flush=True)
        if not cli.dry_run:
            os.execv(sys.executable, command)
        return

    import random
    import numpy as np
    import torch
    from PIL import Image
    from torchvision.transforms import functional as TF
    from util.slconfig import SLConfig
    from models.registry import MODULE_BUILD_FUNCS
    from util.misc import nested_tensor_from_tensor_list
    import models

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    cfg = SLConfig.fromfile(str(config))._cfg_dict.to_dict()
    args = argparse.Namespace(**cfg)
    # if hasattr(args, "paper_prompt_key_path"):
    #     args.prompt_key_path = args.paper_prompt_key_path
    #     args.pool_size = args.paper_prompt_pool_size
    defaults = dict(device=cli.device, seed=42, use_gt_oracle=False,
                    guidance_class="correct", topk=cli.topk, prompt_key_path="",
                    pool_size=8, analysis=False, intra_region=intra,
                    distributed=False, rank=0, world_size=1, gpu=0, amp=False)
    for k, v in defaults.items():
        if k not in ("prompt_key_path", "pool_size") or not hasattr(args, k):
            setattr(args, k, v)
    model, _, postprocessors = MODULE_BUILD_FUNCS.get(args.modelname)(args)
    state = torch.load(checkpoint, map_location="cpu")
    state = state.get("model", state)
    current = model.state_dict()
    mismatched = {k: [list(v.shape), list(current[k].shape)] for k, v in state.items()
                  if k in current and v.shape != current[k].shape}
    if mismatched:
        raise RuntimeError("Checkpoint shape mismatch: " + json.dumps(mismatched))
    result = model.load_state_dict(state, strict=False)
    # Old detector files do not contain separately pretrained prompt/module tensors.
    allowed = ("backbone.0.attn_pool.visual_prompt.", "backbone.0.attn_pool.proj_",
               "backbone.0.bclassifier.")
    missing = [k for k in result.missing_keys if not k.startswith(allowed)]
    if missing or result.unexpected_keys:
        raise RuntimeError("Unmatched detector keys: " + str((missing, result.unexpected_keys)))
    paper_audit = {}
    if "RN" in args.backbone:
        export = torch.load(args.visual_prompt_path, map_location="cpu")
        export = export.get("model", export)
        loaded = model.state_dict()
        for key, value in export.items():
            for prefix in ("backbone.0.", "backbone."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    break
            key = key.replace("attn_pool.", "attnpool.")
            if key.startswith(("attnpool.visual_prompt.", "attnpool.proj_", "bclassifier.")):
                target = "backbone.0." + key.replace("attnpool.", "attn_pool.")
                if target not in loaded or not torch.equal(loaded[target].cpu(), value.cpu()):
                    raise RuntimeError("Paper-module tensor not loaded exactly: " + target)
                paper_audit[target] = list(value.shape)
    model.to(cli.device).eval()
    image_path = cli.image or next((Path(data_root()) / "val2017").glob("*.jpg"))
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    if "RN" in args.backbone:
        annotations = json.load(open(Path(data_root()) / "annotations/instances_val2017_basetarget.json"))
        categories = sorted(annotations["categories"], key=lambda c: c["id"])
        names = [c["name"] for c in categories]
        ids = [c["id"] for c in categories]
        from datasets.ov_coco import make_coco_transforms
    else:
        names = json.load(open(args.all_classes))
        ids = list(range(1, len(names) + 1))
        from datasets.ov_lvis import make_coco_transforms
    tensor, _ = make_coco_transforms("val", args)(image, None)
    with torch.no_grad():
        raw = model(nested_tensor_from_tensor_list([tensor.to(cli.device)]), names)
        if not torch.isfinite(raw["pred_logits"]).all() or not torch.isfinite(raw["pred_boxes"]).all():
            raise RuntimeError("Non-finite model outputs")
        pred = postprocessors["bbox"](raw, torch.tensor([[h, w]], device=cli.device))[0]
    detections = []
    for box, label, score in zip(pred["boxes"].cpu(), pred["labels"].cpu(), pred["scores"].cpu()):
        label = int(label)
        detections.append(dict(category_id=ids[label], category=names[label],
                               score=float(score), bbox_xyxy=box.tolist()))
    if not detections:
        raise RuntimeError("No detections produced")
    report = dict(backbone=cli.backbone, checkpoint=checkpoint, image=str(image_path),
                  input_size=list(tensor.shape[-2:]), use_gt_oracle=False,
                  intra_region=intra, paper_module_checkpoint=getattr(args, "visual_prompt_path", None),
                  routing_keys=getattr(args, "prompt_key_path", None), verified_paper_module_tensors=paper_audit,
                  missing_separately_initialized_keys=result.missing_keys,
                  detection_count=len(detections), detections=detections)
    path = output / "detections.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "detections"}), flush=True)
    print("Saved", path, flush=True)


if __name__ == "__main__":
    main()
