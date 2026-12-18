"""Frozen PM-OVD ViT evaluation on target COCO-format datasets."""
import argparse
import hashlib
import json
from pathlib import Path

from project_paths import ROOT, resource, data_root

CONFIGS = {"vitb16": "OVDQUO_ViTB16.py", "vitl14": "OVDQUO_ViTL14.py"}


def normalize_name(name):
    return " ".join(name.replace("_", " ").casefold().split())


def preflight(cli):
    if cli.backbone not in CONFIGS:
        raise ValueError("Transfer requires an LVIS-trained ViT checkpoint.")
    if not cli.target:
        raise ValueError("Transfer requires --target coco or --target objects365.")
    if not cli.checkpoint:
        raise ValueError("Specify the final PM-OVD LVIS weights with --checkpoint.")
    if cli.batch_size < 1 or cli.num_workers < 0 or (cli.limit is not None and cli.limit < 1):
        raise ValueError("Batch size and limit must be positive; workers must be nonnegative.")
    patch = 16 if cli.backbone == "vitb16" else 14
    if cli.max_size < patch or cli.max_size % patch:
        raise ValueError("Maximum size must be divisible by the backbone patch size.")
    root = cli.data_root or Path(data_root())
    annotation = cli.annotation or root / "annotations" / (
        "instances_val2017_basetarget.json" if cli.target == "coco" else "val.json")
    images_dir = cli.images_dir or root / ("val2017" if cli.target == "coco" else "val")
    classes_path = Path(resource("pretrained", cli.target + "_all_classes.json"))
    variant = "vitb_16" if cli.backbone == "vitb16" else "vitl14x336"
    text_path = Path(resource("pretrained", cli.target + "_with_background_evaclip_" + variant + ".pt"))
    checkpoint = Path(cli.checkpoint).expanduser().resolve()
    for path in [checkpoint, annotation, classes_path, text_path]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)
    names = json.loads(classes_path.read_text())
    annotations = json.loads(annotation.read_text())
    categories = sorted(annotations["categories"], key=lambda item: item["id"])
    expected = 65 if cli.target == "coco" else 365
    if len(names) != expected or len(categories) != expected:
        raise ValueError(f"Target needs {expected} categories, matching its text vocabulary.")
    expected_names = [normalize_name(c["name"]) for c in categories]
    normalized = [normalize_name(name) for name in names]
    if normalized != expected_names:
        raise ValueError("Category order/name mismatch between annotations and target vocabulary.")
    images = sorted(annotations["images"], key=lambda item: item["id"])
    if cli.limit is not None:
        images = images[:cli.limit]
    if not images:
        raise ValueError("No evaluation images selected.")
    missing = [str(images_dir / info["file_name"]) for info in images
               if not (images_dir / info["file_name"]).is_file()]
    if missing:
        raise FileNotFoundError("Missing target image: " + missing[0])
    return dict(annotation=Path(annotation), images_dir=Path(images_dir), checkpoint=checkpoint,
                classes_path=classes_path, text_path=text_path, names=names,
                category_ids=[c["id"] for c in categories], images=images)


def run(cli):
    spec = preflight(cli)
    output = cli.output or ROOT / "outputs" / (cli.backbone + "_transfer_" + cli.target)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(backbone=cli.backbone, source="lvis", target=cli.target,
                  checkpoint=str(spec["checkpoint"]), selected_state="ema_model",
                  annotation=str(spec["annotation"]), images_dir=str(spec["images_dir"]),
                  text_embed=str(spec["text_path"]), all_classes=str(spec["classes_path"]),
                  classes=len(spec["names"]), images=len(spec["images"]),
                  batch_size=cli.batch_size, resolution=[cli.max_size, cli.max_size],
                  target_class_factor=1.0, diagnostic_subset=cli.limit is not None,
                  use_gt_oracle=False, normalization="PM-OVD ViT validation: ImageNet mean/std")
    (output / "transfer_config.json").write_text(json.dumps(report, indent=2))
    print("TRANSFER_CONFIG", json.dumps(report), flush=True)
    if cli.dry_run:
        print("PREFLIGHT_OK: no model inference launched", flush=True)
        return

    import random
    import numpy as np
    import torch
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from torch.utils.data import Dataset, DataLoader
    from util.slconfig import SLConfig
    from util.misc import CollateFn
    from datasets.ov_lvis import make_coco_transforms
    from models.registry import MODULE_BUILD_FUNCS
    import models

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    args = argparse.Namespace(**SLConfig.fromfile(str(
        ROOT / "config/OV_LVIS" / CONFIGS[cli.backbone]))._cfg_dict.to_dict())
    for name, value in dict(device=cli.device, resolution=[cli.max_size, cli.max_size],
                            dataset_file="ovcoco", text_embed=str(spec["text_path"]),
                            all_classes=str(spec["classes_path"]), pseudo_box="",
                            label_map=False, target_class_factor=1.0, analysis=False,
                            use_gt_oracle=False, guidance_class="correct", intra_region=False,
                            topk=getattr(cli, "topk", 50), prompt_key_path="", pool_size=8, distributed=False,
                            rank=0, world_size=1).items():
        setattr(args, name, value)
    model, _, post = MODULE_BUILD_FUNCS.get(args.modelname)(args)
    checkpoint = torch.load(spec["checkpoint"], map_location="cpu")
    if "ema_model" not in checkpoint:
        raise ValueError("This entry requires the full PM-OVD checkpoint with ema_model.")
    state = {k.removeprefix("module."): v for k, v in checkpoint["ema_model"].items()}
    model.load_state_dict(state, strict=True)
    del checkpoint, state
    model.to(cli.device).eval()
    print("STRICT_EMA_CHECKPOINT_LOADED", spec["checkpoint"], flush=True)
    prepare = make_coco_transforms("val", args)

    class TargetImages(Dataset):
        def __len__(self):
            return len(spec["images"])

        def __getitem__(self, index):
            info = spec["images"][index]
            with Image.open(spec["images_dir"] / info["file_name"]) as handle:
                image = handle.convert("RGB")
            target = {"image_id": torch.tensor(info["id"]),
                      "orig_size": torch.tensor([image.height, image.width]),
                      "size": torch.tensor([image.height, image.width])}
            return prepare(image, target)

    loader = DataLoader(TargetImages(), batch_size=cli.batch_size, shuffle=False,
                        num_workers=cli.num_workers, collate_fn=CollateFn(args.resolution))
    predictions = []
    with torch.inference_mode():
        for index, (images, targets) in enumerate(loader):
            raw = model(images.to(cli.device), categories=spec["names"])
            if not torch.isfinite(raw["pred_logits"]).all() or not torch.isfinite(raw["pred_boxes"]).all():
                raise RuntimeError("Non-finite predictions.")
            results = post["bbox"](raw, torch.stack([t["orig_size"] for t in targets]).to(cli.device))
            for target, result in zip(targets, results):
                for box, label, score in zip(result["boxes"].cpu(), result["labels"].cpu(), result["scores"].cpu()):
                    x1, y1, x2, y2 = box.tolist()
                    predictions.append({"image_id": int(target["image_id"]),
                                        "category_id": spec["category_ids"][int(label)],
                                        "score": float(score), "bbox": [x1, y1, x2-x1, y2-y1]})
            if index % 10 == 0 or index + 1 == len(loader):
                print("Transfer:", index + 1, "/", len(loader), flush=True)
    if not predictions:
        raise RuntimeError("No detections generated.")
    (output / "predictions.json").write_text(json.dumps(predictions))
    ground_truth = COCO(str(spec["annotation"]))
    evaluator = COCOeval(ground_truth, ground_truth.loadRes(predictions), "bbox")
    evaluator.params.imgIds = [info["id"] for info in spec["images"]]
    evaluator.params.catIds = spec["category_ids"]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
            "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
    digest = hashlib.sha256()
    with spec["checkpoint"].open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(block)
    report["checkpoint_sha256"] = digest.hexdigest()
    report["metrics_percent"] = dict(zip(keys, (100 * evaluator.stats).tolist()))
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    print("TRANSFER_EVALUATION_OK", json.dumps(report["metrics_percent"]), flush=True)
