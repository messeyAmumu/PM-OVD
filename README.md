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
All checkpoints and visual prompts can be downloaded [here](https://drive.google.com/drive/folders/109LHNysBz7Tmwddqsoun4thwpkTezW4-).


| Backbone | Visual prompts | Fixed routing anchors | Destination |
| --- | --- | --- | --- |
| RN50 | [k8_rn50.pth](https://drive.google.com/file/d/1hasvZB-beTYcOgwqGv1IdDi7uCxfah3o/view) | [routing_keys_k8.pt](https://drive.google.com/file/d/1c7XoGSlz03WnGVR3XXML4iILNi43HbXm/view) | assets/ |
| RN50x4 | [k8_rn50x4.pth](https://drive.google.com/file/d/1EksIHsVdDr4sekEC1zPbj1TaOIRSAF-0/view) | [routing_keys_k8_x4.pt](https://drive.google.com/file/d/1bi79b3su3XqQOwUkGCxgXPcDAwszshaR/view) | assets/ |


| Backbone |  Novel |  Base  |  All  | Rare |  Common  |  Frequent  |  All |Weights |
| -------- | -------| -------| -------| -------| -------| -------| -------|
| RN50     | [checkpoint](https://drive.google.com/file/d/1H2MiLcznuBg_GaEUXJZdG6glFDGF_kfO/view?usp=drive_link)|
| RN50x4   | [checkpoint](https://drive.google.com/file/d/1DE_Y_NwjRtHR-UcVs2yZBKbwwoFzRrWC/view?usp=drive_link)|
| ViT-B16  | [checkpoint](https://drive.google.com/file/d/1L3Iyg-BWcA005ja_24TWsQzSUdG_f7wi/view?usp=drive_link)|
| ViT-L14  | [checkpoint](https://drive.google.com/file/d/1L3Iyg-BWcA005ja_24TWsQzSUdG_f7wi/view?usp=drive_link)|

Detector files go into checkpoints/. Additional backbone resources go into pretrained/: CORA region_prompt_R50.pth / region_prompt_R50x4.pth for ResNet; CLIPSelf EVA backbone weights, LVIS text embeddings, wildcard embeddings and lvis_v1_all_classes.json for ViT.
Download these using the [OV-DQUO resource instructions](https://github.com/xiaomoguhz/OV-DQUO#quick-start). Original CLIP weights are downloaded to the normal CLIP cache when absent.


## Datasets

Prepare COCO 2017 images, OV-COCO base/novel annotations, LVIS v1 annotations and training pseudo-labels following [OV-DQUO](https://github.com/xiaomoguhz/OV-DQUO#prepare-the-datasets).

The expected data root contains train2017/, val2017/ and annotations/. Set the root once:

    export PAPER2_DATA_ROOT=/path/to/coco

Place OW_COCO_R2.json and OW_LVIS_R3.json in ow_labels/ for detector training. Each configuration lists the required resources. --data-root overrides PAPER2_DATA_ROOT.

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


## Acknowledgements

Based on [OV-DQUO](https://github.com/xiaomoguhz/OV-DQUO), [CORA](https://github.com/tgxs002/CORA) and [CLIPSelf](https://github.com/wusize/CLIPSelf). Original source/license headers are retained.
