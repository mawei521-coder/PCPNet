# PCPNet: A Multiscale Framework for Pure Center-Point Object Detection

This repository provides the submission-stage release of PCPNet, including the standalone center-point evaluation code and the saved predictions used in the reported experiments on VisDrone and SeaDronesSee. The evaluation metrics can be reproduced using the provided predictions and the corresponding COCO-format validation annotations, without running model inference.

**Release status:** The PCPNet model implementation, training code, and inference code will be released upon manuscript acceptance.

## Qualitative Results

Representative visualizations of PCPNet on the VisDrone and SeaDronesSee datasets are presented below to illustrate its center-point detection performance in UAV imagery.

### VisDrone

<p align="center">
  <img src="./assets/Images/Visdrone/0000001_05499_d_0000010.png" alt="Qualitative center-point detection results of PCPNet on VisDrone" width="100%">
</p>
<p align="center"><em>Qualitative detection results on the VisDrone dataset.</em></p>

### SeaDronesSee

<p align="center">
  <img src="./assets/Images/SeaDronesSee/310.png" alt="Qualitative center-point detection results of PCPNet on SeaDronesSee" width="100%">
</p>
<p align="center"><em>Qualitative detection results on the SeaDronesSee dataset.</em></p>

## Video Demonstration

The following video illustrates the center-point detection performance of PCPNet on consecutive images from the VisDrone dataset.

https://github.com/user-attachments/assets/49da988a-81f2-4d7b-92fd-06f08c2baf32

## Evaluation Resources


| Resource                                 | Description                                                                                |
| ---------------------------------------- | ------------------------------------------------------------------------------------------ |
| [`val/eval_point.py`](val/eval_point.py) | Standalone center-point evaluation script.                                                 |
| Prediction JSON files                    | Saved PCPNet predictions for the corresponding validation splits.                          |
| COCO-format annotations                  | Ground-truth annotations for the corresponding validation splits, required for evaluation. |

Each prediction record contains `image_id`, `category_id`, `x`, `y`, and `score`, where `x` and `y` denote center-point coordinates in original-image pixels. The image and category IDs must match those in the ground-truth annotations.

The evaluation runs entirely on the CPU and requires neither model weights nor GPU inference.

## Getting Started

### 1. Install Dependencies

Run the following command from the repository root:

```bash
python -m pip install numpy pycocotools
```

### 2. Run the Evaluation

Use the following command to evaluate saved center-point predictions:

```bash
python val/eval_point.py \
    --ann-file "path/to/annotations.json" \
    --pred-file "path/to/predictions.json" \
    --dist-thresholds 5 10 20 \
    --fixed-score-thresh 0.65 \
    --eval-per-class \
    --output "results/metrics.json"
```

**Example: PCPNet-R50 on VisDrone**

```bash
python val/eval_point.py \
    --ann-file "./output/GT/Visdrone/instances_val2017.json" \
    --pred-file "./output/GT/Predictions/PCPNet_R50_VisDrone.json" \
    --dist-thresholds 5 10 20 \
    --fixed-score-thresh 0.65 \
    --eval-per-class \
    --output "VisDrone_metrics.json"
```

For other datasets or model variants, adjust the annotation path, prediction path, confidence threshold, and output path accordingly.

### 3. Evaluation Settings


| Argument               | Description                                                                     |
| ---------------------- | ------------------------------------------------------------------------------- |
| `--ann-file`           | Path to the COCO-format ground-truth annotation JSON.                           |
| `--pred-file`          | Path to the saved center-point prediction JSON.                                 |
| `--dist-thresholds`    | Center-point matching distances in original-image pixels (e.g., 5, 10, and 20). |
| `--fixed-score-thresh` | Fixed confidence threshold for evaluating a specified operating point.          |
| `--score-thresholds`   | Confidence thresholds used to search for the best mean F1 operating point.      |
| `--eval-per-class`     | Enables per-category evaluation.                                                |
| `--output`             | Path to the output JSON file.                                                   |

To reproduce the reported results, use the evaluation settings corresponding to each experiment:

- **Fixed operating point:** Use the reported confidence threshold for the corresponding dataset when reproducing fixed-threshold localization or counting results. The value `0.65` above is an example, not a universal threshold.
- **Best mean F1 operating point:** Match the original confidence sweep using `--score-thresholds`. By default, the evaluator scans thresholds from 0.05 to 0.95 in increments of 0.05.
- **Point AP:** AP is computed using all predictions and their confidence scores in the supplied JSON. Use the original prediction file to preserve the confidence ranking.

Annotations marked `iscrowd` are excluded by default.

## Evaluation Outputs

The evaluator exports both JSON and Excel files from the same computation. For the VisDrone example above, the output files are:

```text
VisDrone_metrics.json
VisDrone_metrics.xlsx
```

The Excel workbook organizes the evaluation results as follows:


| Worksheet       | Contents                                                                                                                                                                                   |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `per_threshold` | Point AP at each matching distance, together with precision, recall, F1, and mean localization error (MLE) at the best mean F1 operating point.                                            |
| `fixed_score`   | Detection and localization metrics at the specified fixed confidence threshold, along with point AP.                                                                                       |
| `summary`       | Mean AP and image-level counting errors (MAE and RMSE). Use`counting_fixed_score` for fixed-threshold results and `counting_best_mean_f1` for results at the best mean F1 operating point. |
| `per_class`     | Per-category metrics when`--eval-per-class` is enabled.                                                                                                                                    |

All matching distances in AP@5, AP@10, and AP@20 are measured in original-image pixels. AP values are reported on a scale from 0 to 1.
