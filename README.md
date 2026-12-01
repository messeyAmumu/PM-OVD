# Visual-Conditioned Dynamic Prompting and Pseudo-Label Guided Intra-Region Modeling for Open-Vocabulary Object Detection


> **Visual-Conditioned Dynamic Prompting and Pseudo-Label Guided Intra-Region Modeling for Open-Vocabulary Object Detection** <br>
> [Zhaocheng Xu](https://https://github.com/messeyAmumu), Yan Tian, Ruili Wang <br>


<p align="center">
  <img src="./docs/images/pretraining.pdf" alt="Pre-training" width="800">
  <br>
  (a) Pre-training
</p>

<p align="center">
  <img src="./docs/images/detection.pdf" alt="Detection pipeline" width="800">
  <br>
  (b) Detection pipeline
</p>

## Overview

We propose a DETR-based open-vocabulary object detection method based on [OV-DQUO](https://arxiv.org/abs/2405.17913). Our method demonstrates **state-of-the-art** results on both COCO and LVIS OVD benchmarks.

## Outline

1. [Environment and Datasets](#environment-and-datasets)
2. [Model Zoo](#model-zoo)
3. [Evaluation](#evaluation)
4. [Training OVD](#training-ovd)
5. [Acknowledgement](#acknowledgement)

## Environment and Datasets

We follow the baseline method: [OV-DQUO](https://arxiv.org/abs/2405.17913), therefore, everything about Environment and Datasets can be found [here](https://github.com/xiaomoguhz/OV-DQUO/tree/main?tab=readme-ov-file).


## Model Zoo
The checkpoint for visual prompts can be downloaded [here](https://drive.google.com/file/d/1kr7WRYMfqza9e8tJFeU_-Fth1aayZIOa/view?usp=drive_link) for configuring the "visual_prompt_path" in the main.py script.

### OV-COCO
| Model name    | __AP50_Novel__  |  Checkpoint |
| ------------  | :------------:  | :------------: |
| OVDQUO_RN50_COCO   | __42.5__ | [model](https://drive.google.com/file/d/17Nlo0V4jrJz0bNvivfFXcOcaYZq-Up3x/view?usp=sharing)  |
| OVDQUO_RN50x4_COCO | __49.0__ |  [model](https://drive.google.com/file/d/1bDxIj1spUmqrMRNHGzK5TZd9uhL9T1KG/view?usp=sharing) |

### OV-LVIS
| Model name    | mAP_rare     | Checkpoint |
| ------------  | :------------: | :------------: |
| OVDQUO_ViT-B/16_LVIS | __30.8__ | [model](https://drive.google.com/file/d/15bVUiHP14ChzLGzU3DA_4J7O1vaox51a/view?usp=sharing) |   
| OVDQUO_ViT-L/14_LVIS | __40.7__ | [model](https://drive.google.com/file/d/1yQfWsoW9meZtKWhs2e9S9EPwi8lxqJei/view?usp=sharing) | 


## Evaluation
Due to hardware constraints, we only offer a command that runs locally on a single card：

```
# R50
nohup python main.py --eval   --config_file config/OV_COCO/OVDQUO_RN50.py   --resume /home/ov_dquo_logs/ckpt/OVDQUO_RN50_COCO.pth   --output_dir outputs/eval_rn50 > outputs/rn50.log 2>&1 &
# R50x4
nohup python main.py --eval   --config_file config/OV_COCO/OVDQUO_RN50x4.py   --resume /home/ov_dquo_logs/ckpt/OVDQUO_RN50x4_COCO.pth   --output_dir outputs/eval_rn50x4 > outputs/rn50x4.log 2>&1 &
```

```
# vit-b
nohup python main.py --eval   --config_file config/OV_LVIS/OVDQUO_ViTB16.py   --resume /home/ov_dquo_logs/ckpt/OVDQUO_ViT-B16_LVIS.pth   --output_dir outputs/eval_vitb16 > outputs/vitb16.log 2>&1 &
# vit-l
nohup python main.py --eval   --config_file config/OV_LVIS/OVDQUO_ViTL14.py   --resume /home/ov_dquo_logs/ckpt/OVDQUO_ViT-L14_LVIS.pth   --output_dir outputs/eval_vitl14 > outputs/vitl14.log 2>&1 &
```

## Training OVD

```
python main.py --config_file /path/to/the/config/file --resume /path/to/the/resume/file --batch_size 4 --output_dir /your/output/dir

```


### Acknowledgement

This repository was built on top of [CORA](https://github.com/tgxs002/CORA/tree/master) and [OV-DQUO](https://arxiv.org/abs/2405.17913). We thank the effort from the community.
