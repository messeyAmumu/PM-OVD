# PM-OVD

**Visual-Conditioned Dynamic Prompting and Category-Guided Intra-Region Modeling for Open-Vocabulary Detection**

Zhaocheng Xu, Erjun Sun, Qing Chen, Yi Wang, Xizheng Zhang, Yan Tian, Ruili Wang

PM-OVD combines **Visual-Conditioned Dynamic Prompting (VDP)** and **Category-Guided Intra-Region Modeling (CGIM)** for open-vocabulary detection, built on [OV-DQUO](https://github.com/xiaomoguhz/OV-DQUO).
The title and author list follow the author-supplied manuscript. A public manuscript/PDF download URL has not yet been provided.

<p align="center">
  <img src="banner.png" alt="Pre-training" width="800"><br>
  (a) Pre-training
</p>
<p align="center">
  <img src="banner1.png" alt="Detection pipeline" width="800"><br>
  (b) Detection pipeline
</p>

## Environment

Linux, an NVIDIA GPU and a CUDA-capable compiler are required. From the repository root:

    conda env create -f environment.yml
    conda activate paper2-ovd
    bash scripts/install.sh

On the existing server, the already validated sip-ovd-clean-20261130 environment can also be used. The install script compiles the bundled DeformableAttention sources; no SIP-OVD source import is required.


## Weights
The checkpoints and visual prompts can be downloaded [here](https://drive.google.com/drive/folders/109LHNysBz7Tmwddqsoun4thwpkTezW4-).

|         Method        |          Backbone      | Novel |  Base  |  All  | Checkpoint |
|-----------------------|------------------------|-------|--------|-------|------------|
|         Ours          |          RN50          |  36.3 |  37.8  |  37.4 | [Checkpoint](https://drive.google.com/file/d/1H2MiLcznuBg_GaEUXJZdG6glFDGF_kfO/view) |
|      Ours(updated one)|          RN50x4        |  36.5 |  38.5  |  38.0 | [Checkpoint](https://drive.google.com/file/d/1H2MiLcznuBg_GaEUXJZdG6glFDGF_kfO/view?usp=drive_link)|


| Backbone | Module checkpoint | Fixed routing anchors | Destination |
| --- | --- | --- | --- |
| RN50 | [k8_rn50.pth](https://drive.google.com/file/d/1hasvZB-beTYcOgwqGv1IdDi7uCxfah3o/view) | [routing_keys_k8.pt](https://drive.google.com/file/d/1c7XoGSlz03WnGVR3XXML4iILNi43HbXm/view) | assets/ |
| RN50x4 | [k8_rn50x4.pth](https://drive.google.com/file/d/1EksIHsVdDr4sekEC1zPbj1TaOIRSAF-0/view) | [routing_keys_k8_x4.pt](https://drive.google.com/file/d/1bi79b3su3XqQOwUkGCxgXPcDAwszshaR/view) | assets/ |


| Backbone | Detector checkpoint |
| ------- | ------- |
| RN50    |  [checkpoint](https://drive.google.com/drive/folders/109LHNysBz7Tmwddqsoun4thwpkTezW4-) |
| RN50x4  | [checkpoint](https://drive.google.com/file/d/1bDxIj1spUmqrMRNHGzK5TZd9uhL9T1KG/view) |
| ViT-B16 | [checkpoint](https://drive.google.com/file/d/15bVUiHP14ChzLGzU3DA_4J7O1vaox51a/view) |
| ViT-L14 | [checkpoint](https://drive.google.com/file/d/1yQfWsoW9meZtKWhs2e9S9EPwi8lxqJei/view) |

    python tools/download_weights.py --group detectors

Detector files go into checkpoints/. Additional backbone resources go into pretrained/: CORA region_prompt_R50.pth / region_prompt_R50x4.pth for ResNet; CLIPSelf EVA backbone weights, LVIS text embeddings, wildcard embeddings and lvis_v1_all_classes.json for ViT.
Download these using the [OV-DQUO resource instructions](https://github.com/xiaomoguhz/OV-DQUO#quick-start). Original CLIP weights are downloaded to the normal CLIP cache when absent.

On the existing server, resources under /home/ov_dquo_logs/ are reused as fallbacks. New machines can use repository-relative folders or set PAPER2_PRETRAINED_DIR, PAPER2_CHECKPOINTS_DIR and PAPER2_OW_LABELS_DIR.

## Datasets

Prepare COCO 2017 images, OV-COCO base/novel annotations, LVIS v1 annotations and training pseudo-labels following [OV-DQUO](https://github.com/xiaomoguhz/OV-DQUO#prepare-the-datasets).

The expected data root contains train2017/, val2017/ and annotations/. Set the root once:

    export PAPER2_DATA_ROOT=/path/to/coco

Place OW_COCO_R2.json and OW_LVIS_R3.json in ow_labels/ for detector training. Each configuration lists the required resources. --data-root overrides PAPER2_DATA_ROOT.

## Single-image detection

    python run.py detect --backbone rn50 --image /path/to/image.jpg
    python run.py detect --backbone rn50x4 --image /path/to/image.jpg
    python run.py detect --backbone vitb16 --image /path/to/image.jpg
    python run.py detect --backbone vitl14 --image /path/to/image.jpg

Detections, scores, checkpoint provenance and module-loading checks are saved to outputs/detect_BACKBONE/detections.json. No GT boxes/labels or oracle guidance are used. These commands do not compute AP.

## Full evaluation

    python run.py evaluate --backbone rn50
    python run.py evaluate --backbone rn50x4
    python run.py evaluate --backbone vitb16
    python run.py evaluate --backbone vitl14

Results are written under outputs/evaluate_BACKBONE/, including log.txt. Evaluation uses the EMA state when available. --batch-size controls evaluation batching; the safe default is 1. --dry-run validates and prints a command without launching a job.

## Detector training

    python run.py train --backbone rn50
    python run.py train --backbone rn50x4
    python run.py train --backbone vitb16
    python run.py train --backbone vitl14

The detector is initialized from the selected checkpoint. CLIP and pretrained ResNet VDP/CGIM modules remain frozen; ViT retains its existing detector-training path. Use --batch-size N to change the batch size and --dry-run to inspect a command. Standalone module pretraining is not included in these detector-training commands.


## Cross-dataset transfer

Use the final LVIS-trained PM-OVD checkpoint containing an `ema_model` state.
This evaluates the frozen detector on target categories without target-domain
training. On the supplied server, the identified L/14 checkpoint is
`/home/third_paper/OVDQUO_ViT-L14_LVIS_408.pth`.

Set the paths for your machine (the supplied server uses `/home/coco` for both
target datasets):

```bash
export PM_L14_CHECKPOINT=/path/to/OVDQUO_ViT-L14_LVIS_408.pth
export PAPER2_DATA_ROOT=/path/to/coco

# LVIS -> COCO-OVD
python run.py transfer --backbone vitl14 --checkpoint "$PM_L14_CHECKPOINT" \
  --target coco --data-root "$PAPER2_DATA_ROOT" \
  --batch-size 16 --max-size 896 --num-workers 0 \
  --output outputs/pm_l14_transfer_coco

# LVIS -> Objects365
python run.py transfer --backbone vitl14 --checkpoint "$PM_L14_CHECKPOINT" \
  --target objects365 --data-root "$PAPER2_DATA_ROOT" \
  --batch-size 16 --max-size 896 --num-workers 0 \
  --output outputs/pm_l14_transfer_objects365
```

COCO uses 65 categories and 4,836 images; Objects365 uses 365 categories and
30,000 images. The default target annotations are
`annotations/instances_val2017_basetarget.json` and `annotations/val.json`;
image directories are `val2017/` and `val/`, respectively. Use `--annotation`
and `--images-dir` when your layout differs.

The entry automatically loads matching target text embeddings, disables the
wildcard embedding and GT/oracle guidance, uses `target_class_factor=1`, and
strictly loads EMA parameters. It uses PM-OVD's ViT validation preprocessing
(ImageNet normalization and aspect-preserving resize/padding to the specified
canvas). No source or import from SIP-OVD is required.

Each run saves `transfer_config.json`, `predictions.json`, and
`metrics.json`; the `metrics_percent` values are already percentages. Add
`--dry-run` for path/category/image preflight only, or `--limit 2` for a
diagnostic inference check. Omit both for a full evaluation. Run the two full
evaluations sequentially after any active LVIS evaluation.

Both target entries passed two-image inference/scoring checks. These diagnostic
scores are not full-dataset transfer results; see
[transfer-entry validation](docs/validation/transfer_entry_20261203.json).

## Modules and validation scope

- VDP: models/paper_modules/vdp.py, class VDP.
- CGIM: models/paper_modules/cgim.py, class CGIM.
- [Module map](MODULE_MAP.md) and [manuscript alignment notes](docs/MANUSCRIPT_ALIGNMENT.md).

Legacy imports and parameter keys remain compatible; no checkpoint conversion is needed. Both extracted modules were checked for identical outputs against their pre-refactor implementations. Four-backbone single-image inference and training/evaluation command validation were completed; no new training or full-dataset benchmark was performed during this organization.

The existing implementation has integration-position and token/grid-setting differences from the supplied manuscript. These are explicitly documented in the alignment notes. Renaming modules is not presented as proof of reproducing manuscript benchmark numbers.

## Acknowledgements

Based on [OV-DQUO](https://github.com/xiaomoguhz/OV-DQUO), [CORA](https://github.com/tgxs002/CORA) and [CLIPSelf](https://github.com/wusize/CLIPSelf). Original source/license headers are retained.
