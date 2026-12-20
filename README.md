# Foundation-Model Feature Fusion for Camera-Robust Plasma-Cell Segmentation

Code and results for the paper:

> **Foundation-Model Feature Fusion for Camera-Robust Plasma-Cell Segmentation in Multiple Myeloma Microscopy: A Controlled Study on SegPC-2021.** *[Authors]*, *[Journal, year]* (under review).

We test whether features from a self-supervised vision foundation model (DINOv2) make a U-Net-style plasma-cell segmenter more robust when the microscope changes, and at what cost. On SegPC-2021 we compare **seven models over three seeds and two protocols**:
- the **official** train/validation split, and
- a **camera-shift** protocol: train on Olympus images, test on all 55 Nikon images.

We also compare against a COCO-pretrained **Mask R-CNN** using the challenge's official-style mean IoU.

**Main findings:** fusing DINOv2 features into an attention U-Net at two decoder scales raised whole-cell Dice from 0.818 to 0.832 on the official split, and from 0.731 to 0.824 under camera shift. Single-scale DINOv2 fusion did not share this robustness (0.740). Mask R-CNN reached a clearly higher official-style mIoU (0.873 versus 0.784).

---

## Repository contents

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── segpc_segmentation_dinov2_fusion.ipynb   all models, protocols, statistics and exports (presets in the first cell)
└── results/
    ├── paper_tables/                   every results table of the paper as CSV (values as reported)
    │   ├── table3_dataset.csv
    │   ├── table6_official_protocol.csv            7 models, mean ± SD over 3 seeds
    │   ├── table7_camera_shift_protocol.csv        7 models, mean ± SD over 3 seeds
    │   ├── table8_protocol_gap.csv
    │   ├── table9_paired_vs_attunet_dino_ms.csv    bootstrap CI + Holm-corrected p
    │   ├── table10_official_style_miou.csv
    │   ├── table11_dice_iou_consistency.csv
    │   └── table12_cost_model.csv                  predicted vs measured parameters/FLOPs, latency
    └── runs_768_official_vs_maskrcnn/  raw output of the 768-px run (Table 10)
        ├── summary.csv, official_style_summary.csv, selection_scores.csv,
        ├── paired_tests.csv, efficiency.csv, fullres_export_check.csv
        └── training_log.txt
```

*[Add the raw results bundles of the 512-px runs (`segpc_results_bundle_*.zip`: per-image metrics of every run, per-run metrics, selection scores, paired tests, camera breakdown, figures) under `results/runs_512/`.]*

Model checkpoints are **not** stored in Git (about 110 MB each). *[Link to a GitHub Release / Zenodo / Kaggle dataset to be added.]* The checkpoint `official__attunet_dino_ms__s1/final_ema_fp16.pt` (768 px, official training split only) is also the segmentation stage of our follow-up study on plasma-cell classification.

---

## Data

| Dataset | Source |
|---|---|
| SegPC-2021 (Gupta et al., *Medical Image Analysis* 83:102677, 2023) | IEEE DataPort, DOI [10.21227/7np1-2q42](https://doi.org/10.21227/7np1-2q42); Kaggle mirror used in our runs: `sbilab/segpc2021dataset` |

| Split | Images | Olympus | Nikon | Annotated cells |
|---|---|---|---|---|
| Official train | 298 | 265 | 33 | 1,643 |
| Official validation | 200 | 178 | 22 | 990 |
| Test (unlabelled) | 277 | – | – | – |

The data are not redistributed here. The notebook finds the `train/x`, `train/y`, `validation/x`, `validation/y` folders anywhere under `/kaggle/input` and decodes both mask encodings automatically.

---

## Models (`SEGPC_VARIANTS`)

| Name in the paper | Variant key | Attention gates | Transformer branch | Fusion strides |
|---|---|---|---|---|
| U-Net | `unet` | no | none | – |
| Att. U-Net + ViT (concat) | `attunet_vit_cat` | yes | ImageNet ViT-S/16 | 32 |
| Att. U-Net + DINOv2 (concat) | `attunet_dino_cat` | yes | DINOv2 ViT-S/14 | 32 |
| **Att. U-Net + DINOv2 (multi-scale), proposed** | `attunet_dino_ms` | yes | DINOv2 ViT-S/14 | 32, 16 |
| Att. U-Net + ViT (multi-scale), ablation | `attunet_vit_ms` | yes | ImageNet ViT-S/16 | 32, 16 |
| U-Net + DINOv2 (multi-scale), ablation | `unet_dino_ms` | no | DINOv2 ViT-S/14 | 32, 16 |
| Mask R-CNN (baseline) | `maskrcnn` | – | – | – |

All segmentation models use an ImageNet ResNet-50 encoder. The notebook also has `attunet`, `attunet_vit_xattn` and `attunet_dino_xattn` (cross-attention fusion), which were explored in preliminary experiments (paper, Appendix C) but are not part of the comparison.

---

## Software versions

Tested on Kaggle notebooks with one **NVIDIA Tesla T4 (16 GB)**: Python 3.13, PyTorch 2.11.0 (+cu130), timm 1.0.30, NumPy 2.1, OpenCV 4.14.
Pretrained weights are downloaded automatically:
- `resnet50` (timm, ImageNet)
- `vit_small_patch16_224.augreg_in21k_ft_in1k`
- `vit_small_patch14_dinov2.lvd142m`
- torchvision `maskrcnn_resnet50_fpn` (COCO)

Every results bundle contains `environment.txt` (exact versions and GPU) and `config.json` (all settings). See `requirements.txt` for running outside Kaggle.

---

## How to run (Kaggle)

### 1. Set up
1. Kaggle → *Create* → *New Notebook* → *File* → *Import Notebook* → `notebooks/segpc_segmentation_dinov2_fusion.ipynb`.
2. *Add Input*: SegPC-2021 (e.g. `sbilab/segpc2021dataset`).
3. *Settings*: **Accelerator = GPU T4**, **Internet = On**.
4. Choose a preset in the first cell (`PRESET = ...`), then *Save Version → Save & Run All*. Only saved versions keep their output.

### 2. Presets

| Preset | Reproduces | What it runs |
|---|---|---|
| `smoke` | – | about 5 min on a small subset: checks paths, downloads and every stage |
| `main_512` | Tables 6–9, 11, 12 | 7 models × 3 seeds × 2 protocols (`official`, `cam_olympus2nikon`) at 512 px, batch 8 |
| `highres_768` | Table 10 | proposed model and Mask R-CNN at 768 px (seed 1, official protocol) with full-resolution export and official-style mIoU; plus a `full` model trained on train + validation that only writes masks for the 277 unlabelled test images. Measured: about 2.9 h on a T4 |

`main_512` trains 42 runs, more than one 12-hour Kaggle session can hold, so split it, for example by seed: `SEGPC_SEEDS = "0"`, then `"0,1"`, then `"0,1,2"`. In each new session, attach the previous session's output (*Add Input → Your Work → Notebooks*) and set `SEGPC_IMPORT` to it. Finished runs (`DONE`) are skipped, and the tables are rebuilt from all runs. To only rebuild the tables from imported runs, set `SEGPC_SKIP_TRAIN = "1"`. Time one epoch first; speed varies by GPU.

### 3. Main settings

| Variable | Meaning |
|---|---|
| `SEGPC_IMG` | network input size (512 or 768); instance thresholds scale with (size/512)² |
| `SEGPC_VARIANTS` | models to train (see the table above) |
| `SEGPC_PROTOCOLS` | `official`, `cam_olympus2nikon`, `cam_nikon2olympus` (stress test, about 55 training images), `full` (train + validation, test export only) |
| `SEGPC_SEEDS` | seeds, e.g. `"0,1,2"` |
| `SEGPC_REF` | reference model for paired tests (choose from the selection scores) |
| `SEGPC_BS`, `SEGPC_MRCNN_BS` | batch sizes (reduce on out-of-memory) |
| `SEGPC_EPOCHS`, `SEGPC_MRCNN_EPOCHS` | 60 and 40 by default |
| `SEGPC_LOSS` | `ce_dice` (paper) or `gce_dice` (noise-robust) |
| `SEGPC_EXPORT_FULLRES` | write full-resolution masks of official-protocol runs and compute the official-style mIoU |
| `SEGPC_EXPORT_TEST` | write masks for the unlabelled test images (leaderboard submission) |
| `SEGPC_SAVE_CKPT` | keep the final EMA weights (`final_ema_fp16.pt`) |
| `SEGPC_IMPORT` | folder with finished runs from an earlier session |

### 4. Outputs
Everything is written to `SEGPC_OUT` and zipped into `segpc_results_bundle_<timestamp>.zip`:
- `summary_mean_std_over_seeds.csv`: Tables 6–7
- `per_run_metrics.csv`, `per_image_all_runs.csv`: every test image of every run
- `selection_scores.csv`: selection-set Dice used to choose the proposed model
- `paired_tests.csv`: Table 9 (paired bootstrap CI, Wilcoxon, Holm)
- `breakdown_by_camera.csv`, `efficiency.csv`, `official_style_summary.csv`
- `figures/`: qualitative results and training curves
- `runs/<protocol>__<variant>__s<seed>/`: `per_image.csv`, `history.json`, `preds.npz`
- `RESULTS_SUMMARY.txt`, `config.json`, `environment.txt`

With full-resolution export, `segpc_fullres_exports_<timestamp>.zip` holds one zip of full-resolution validation masks per run (`<run>.zip`) and test masks (`<run>__test.zip`), ready for the official SegPC evaluation scripts.

---

## Reproducibility rules used in the paper
- The **proposed model is chosen on selection-set Dice** averaged over seeds, never on test results.
- **Every** trained model is reported. There is no early stopping: the final EMA weights are used.
- **Splits:**
  - Official protocol: training on the official training images, with a camera-stratified 15% selection set; the 200 validation images are used only for testing.
  - Camera-shift protocol: training on all 443 Olympus images (15% selection set); testing on all 55 Nikon images.
  - The seed controls initialisation, augmentation and the selection split.
- **Our instance metrics** (F1 at IoU thresholds, matched IoU) are computed by the notebook. The **official-style mIoU** follows the logic of the challenge's evaluation script. By Proposition 3(a) of the paper, extra predictions cannot lower it, so read it alongside F1.
- **Caveats:** SegPC releases no patient identifiers, so images of one patient may appear in both training and test sets. Labels are semi-automatic and cover only cells of interest.

---

## Main results (mean ± SD over 3 seeds; full tables in `results/paper_tables/`)

| Model | Official: Dice whole | Official: F1@0.5 | Camera shift: Dice whole | Camera shift: F1@0.5 |
|---|---|---|---|---|
| U-Net | 0.818 ± 0.001 | 0.764 ± 0.001 | 0.731 ± 0.042 | 0.644 ± 0.065 |
| Att. U-Net + ViT (concat) | 0.813 ± 0.004 | 0.771 ± 0.004 | 0.809 ± 0.003 | 0.782 ± 0.010 |
| Att. U-Net + DINOv2 (concat) | 0.828 ± 0.005 | 0.790 ± 0.015 | 0.740 ± 0.031 | 0.654 ± 0.031 |
| **Att. U-Net + DINOv2 (multi-scale)** | **0.832 ± 0.002** | **0.796 ± 0.004** | **0.824 ± 0.006** | **0.793 ± 0.012** |
| Att. U-Net + ViT (multi-scale) | 0.818 ± 0.004 | 0.782 ± 0.006 | 0.798 ± 0.001 | 0.770 ± 0.015 |
| U-Net + DINOv2 (multi-scale) | 0.826 ± 0.006 | 0.786 ± 0.006 | 0.798 ± 0.025 | 0.747 ± 0.040 |
| Mask R-CNN | 0.793 ± 0.002 | 0.774 ± 0.005 | 0.777 ± 0.003 | 0.769 ± 0.006 |

Official-style mIoU on the 200 validation images (seed 1): proposed model 0.784 (512 and 768 px); Mask R-CNN 0.873 (768 px).

---

## Citation
```bibtex
@article{paper1,
  title   = {Foundation-Model Feature Fusion for Camera-Robust Plasma-Cell Segmentation in Multiple Myeloma Microscopy: A Controlled Study on {SegPC-2021}},
  author  = {[Authors]},
  journal = {[Journal]},
  year    = {[Year]}
}
```
Please also cite the dataset: Gupta et al., *SegPC-2021: A challenge & dataset on segmentation of Multiple Myeloma plasma cells from microscopic images*, Medical Image Analysis 83:102677, 2023.

## Licence
*[Choose a licence for the code, e.g. MIT. SegPC-2021 keeps its own terms of use on IEEE DataPort.]*
