"""PCPNet center-point metrics and standalone evaluation of saved predictions."""

import argparse
import os
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from pycocotools.coco import COCO



def bbox_to_center_xywh(bbox: List[float]) -> Tuple[float, float]:
    """COCO bbox [x, y, w, h] -> center [cx, cy]."""
    x, y, w, h = bbox
    return float(x + w * 0.5), float(y + h * 0.5)


def load_gt_from_coco_fast(coco_gt: COCO, ignore_crowd: bool = True):
    """
    从 COCO bbox 标注中提取中心点 GT。

    返回:
        gt_by_key[(image_id, category_id)] = {
            "points": np.ndarray [N, 2], float32,
            "areas":  np.ndarray [N], float32
        }
        total_gt: int
        img_ids: list[int]
    """
    tmp_points = defaultdict(list)
    tmp_areas = defaultdict(list)

    img_ids = sorted(coco_gt.getImgIds())
    total_gt = 0

    for img_id in img_ids:
        ann_ids = coco_gt.getAnnIds(imgIds=[img_id])
        anns = coco_gt.loadAnns(ann_ids)

        for ann in anns:
            if ignore_crowd and ann.get("iscrowd", 0) == 1:
                continue
            if "bbox" not in ann:
                continue

            bbox = ann["bbox"]
            if len(bbox) != 4:
                continue

            w, h = float(bbox[2]), float(bbox[3])
            if w <= 0 or h <= 0:
                continue

            img_id_int = int(img_id)
            cat_id_int = int(ann["category_id"])
            cx, cy = bbox_to_center_xywh(bbox)
            area = float(ann.get("area", w * h))

            key = (img_id_int, cat_id_int)
            tmp_points[key].append([cx, cy])
            tmp_areas[key].append(max(area, 1e-6))
            total_gt += 1

    gt_by_key = {}
    for key in tmp_points:
        gt_by_key[key] = {
            "points": np.asarray(tmp_points[key], dtype=np.float32),
            "areas": np.asarray(tmp_areas[key], dtype=np.float32)
        }

    return gt_by_key, total_gt, img_ids


def load_predictions_fast(pred_file: str):
    """
    读取预测中心点 JSON，并返回两种结构：
        pred_list: list[dict]
        pred_by_key[(image_id, category_id)] = list[dict]
    """
    with open(pred_file, "r", encoding="utf-8") as f:
        raw_preds = json.load(f)

    pred_list = []
    pred_by_key = defaultdict(list)

    for p in raw_preds:
        try:
            item = {
                "image_id": int(p["image_id"]),
                "category_id": int(p["category_id"]),
                "x": float(p["x"]),
                "y": float(p["y"]),
                "score": float(p["score"])
            }
        except KeyError as e:
            raise KeyError(f"预测 JSON 缺少字段: {e}. 每条预测需要 image_id/category_id/x/y/score")

        pred_list.append(item)
        pred_by_key[(item["image_id"], item["category_id"])].append(item)

    # 每个 group 内提前按 score 降序排序，后续多阈值复用
    for key in pred_by_key:
        pred_by_key[key].sort(key=lambda x: x["score"], reverse=True)

    return pred_list, pred_by_key


def compute_prediction_score_stats(pred_list: List[Dict[str, Any]]):
    if len(pred_list) == 0:
        return {
            "num_predictions": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
        }

    scores = np.asarray([float(p["score"]) for p in pred_list], dtype=np.float32)
    return {
        "num_predictions": int(scores.size),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "p50": float(np.percentile(scores, 50)),
        "p75": float(np.percentile(scores, 75)),
        "p90": float(np.percentile(scores, 90)),
        "p95": float(np.percentile(scores, 95)),
        "p99": float(np.percentile(scores, 99)),
    }


def greedy_match_group(
    gt_points: np.ndarray,
    gt_areas: np.ndarray,
    preds: List[Dict[str, Any]],
    dist_thresh: float,
    score_thresh: Optional[float] = None,
    collect_distance: bool = True
):
    """
    对单个 (image_id, category_id) group 做 greedy matching。

    preds 必须已按 score 降序排列。
    返回:
        tp, fp, matched_distances, matched_norm_distances, pred_used
    """
    num_gt = int(gt_points.shape[0])
    matched = np.zeros(num_gt, dtype=bool)

    tp = 0
    fp = 0
    pred_used = 0
    matched_distances = []
    matched_norm_distances = []

    for p in preds:
        score = float(p["score"])
        if score_thresh is not None and score < score_thresh:
            # 因为 preds 已按降序排列，后续分数只会更低
            break

        pred_used += 1

        if num_gt == 0:
            fp += 1
            continue

        unmatched_idx = np.where(~matched)[0]
        if unmatched_idx.size == 0:
            fp += 1
            continue

        pred_xy = np.asarray([p["x"], p["y"]], dtype=np.float32)
        diff = gt_points[unmatched_idx] - pred_xy[None, :]
        dists = np.sqrt(np.sum(diff * diff, axis=1))

        local_best = int(np.argmin(dists))
        best_dist = float(dists[local_best])
        best_gt_idx = int(unmatched_idx[local_best])

        if best_dist <= dist_thresh:
            tp += 1
            matched[best_gt_idx] = True

            if collect_distance:
                matched_distances.append(best_dist)
                obj_scale = float(np.sqrt(max(float(gt_areas[best_gt_idx]), 1e-6)))
                matched_norm_distances.append(best_dist / obj_scale)
        else:
            fp += 1

    return tp, fp, matched_distances, matched_norm_distances, pred_used


def match_predictions_at_threshold_fast(
    gt_by_key: Dict[Tuple[int, int], Dict[str, np.ndarray]],
    pred_by_key: Dict[Tuple[int, int], List[Dict[str, Any]]],
    total_gt: int,
    dist_thresh: float = 10.0,
    score_thresh: float = 0.05
):
    """
    固定 score_thresh 下计算 TP/FP/FN/P/R/F1/MLE/NMLE。
    不修改 GT，不需要 deepcopy。
    """
    tp_total = 0
    fp_total = 0
    pred_used_total = 0
    all_dists = []
    all_norm_dists = []

    all_keys = set(gt_by_key.keys()) | set(pred_by_key.keys())

    for key in all_keys:
        gt_pack = gt_by_key.get(key, None)
        if gt_pack is None:
            gt_points = np.zeros((0, 2), dtype=np.float32)
            gt_areas = np.zeros((0,), dtype=np.float32)
        else:
            gt_points = gt_pack["points"]
            gt_areas = gt_pack["areas"]

        preds = pred_by_key.get(key, [])

        tp, fp, dists, norm_dists, pred_used = greedy_match_group(
            gt_points=gt_points,
            gt_areas=gt_areas,
            preds=preds,
            dist_thresh=float(dist_thresh),
            score_thresh=float(score_thresh),
            collect_distance=True
        )

        tp_total += tp
        fp_total += fp
        pred_used_total += pred_used
        all_dists.extend(dists)
        all_norm_dists.extend(norm_dists)

    fn_total = int(total_gt - tp_total)

    precision = tp_total / max(tp_total + fp_total, 1e-12)
    recall = tp_total / max(tp_total + fn_total, 1e-12)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)

    mle = float(np.mean(all_dists)) if len(all_dists) > 0 else None
    nmle_obj = float(np.mean(all_norm_dists)) if len(all_norm_dists) > 0 else None

    return {
        "TP": int(tp_total),
        "FP": int(fp_total),
        "FN": int(fn_total),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "MLE": mle,
        "NMLE_obj": nmle_obj,
        "num_gt": int(total_gt),
        "num_pred": int(pred_used_total)
    }


def compute_ap_at_threshold_fast(
    gt_by_key: Dict[Tuple[int, int], Dict[str, np.ndarray]],
    pred_list: List[Dict[str, Any]],
    total_gt: int,
    dist_thresh: float = 10.0
):
    """
    AP@distance，不使用固定 score_thresh。
    全局按 score 降序，然后同图同类一对一匹配。
    不修改 GT，不需要 deepcopy。
    """
    if total_gt <= 0:
        return 0.0

    preds = sorted(pred_list, key=lambda x: x["score"], reverse=True)

    matched_by_key = {
        key: np.zeros(pack["points"].shape[0], dtype=bool)
        for key, pack in gt_by_key.items()
    }

    tp_list = []
    fp_list = []

    for p in preds:
        key = (p["image_id"], p["category_id"])
        gt_pack = gt_by_key.get(key, None)

        if gt_pack is None or gt_pack["points"].shape[0] == 0:
            tp_list.append(0)
            fp_list.append(1)
            continue

        gt_points = gt_pack["points"]
        matched = matched_by_key[key]
        unmatched_idx = np.where(~matched)[0]

        if unmatched_idx.size == 0:
            tp_list.append(0)
            fp_list.append(1)
            continue

        pred_xy = np.asarray([p["x"], p["y"]], dtype=np.float32)
        diff = gt_points[unmatched_idx] - pred_xy[None, :]
        dists = np.sqrt(np.sum(diff * diff, axis=1))

        local_best = int(np.argmin(dists))
        best_dist = float(dists[local_best])
        best_gt_idx = int(unmatched_idx[local_best])

        if best_dist <= dist_thresh:
            matched[best_gt_idx] = True
            tp_list.append(1)
            fp_list.append(0)
        else:
            tp_list.append(0)
            fp_list.append(1)

    if len(tp_list) == 0:
        return 0.0

    tp_cum = np.cumsum(np.asarray(tp_list, dtype=np.float32))
    fp_cum = np.cumsum(np.asarray(fp_list, dtype=np.float32))

    recalls = tp_cum / max(float(total_gt), 1e-12)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    recall_levels = np.linspace(0.0, 1.0, 101)
    ap = 0.0

    for r in recall_levels:
        inds = np.where(recalls >= r)[0]
        ap += (float(np.max(precisions[inds])) if inds.size > 0 else 0.0) / 101.0

    return float(ap)


def compute_counting_metrics_fast(
    coco_gt: COCO,
    pred_list: List[Dict[str, Any]],
    score_thresh: float = 0.05,
    ignore_crowd: bool = True
):
    """每张图目标总数的 MAE/MSE/RMSE/Bias/rMAE/rRMSE。"""
    img_ids = sorted(coco_gt.getImgIds())

    gt_count = {int(img_id): 0 for img_id in img_ids}
    pred_count = {int(img_id): 0 for img_id in img_ids}

    for img_id in img_ids:
        ann_ids = coco_gt.getAnnIds(imgIds=[img_id])
        anns = coco_gt.loadAnns(ann_ids)
        if ignore_crowd:
            anns = [ann for ann in anns if ann.get("iscrowd", 0) == 0]
        gt_count[int(img_id)] = len(anns)

    for p in pred_list:
        if float(p["score"]) < score_thresh:
            continue
        img_id = int(p["image_id"])
        if img_id in pred_count:
            pred_count[img_id] += 1

    gt_counts = np.asarray([gt_count[int(img_id)] for img_id in img_ids], dtype=np.float32)
    pred_counts = np.asarray([pred_count[int(img_id)] for img_id in img_ids], dtype=np.float32)

    errors = pred_counts - gt_counts
    abs_errors = np.abs(errors)
    sq_errors = errors ** 2

    mae = float(np.mean(abs_errors)) if len(img_ids) > 0 else 0.0
    mse = float(np.mean(sq_errors)) if len(img_ids) > 0 else 0.0
    rmse = float(np.sqrt(mse))
    bias = float(np.mean(errors)) if len(img_ids) > 0 else 0.0

    mean_gt_count = float(np.mean(gt_counts)) if len(img_ids) > 0 else 0.0
    mean_pred_count = float(np.mean(pred_counts)) if len(img_ids) > 0 else 0.0

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "Bias": bias,
        "rMAE": float(mae / max(mean_gt_count, 1e-12)),
        "rRMSE": float(rmse / max(mean_gt_count, 1e-12)),
        "Mean_GT_Count": mean_gt_count,
        "Mean_Pred_Count": mean_pred_count,
        "Total_GT_Count": int(np.sum(gt_counts)),
        "Total_Pred_Count": int(np.sum(pred_counts)),
        "num_images": int(len(img_ids))
    }


def compute_counting_sweep_fast(
    coco_gt: COCO,
    pred_list: List[Dict[str, Any]],
    score_thresholds: List[float],
    ignore_crowd: bool = True,
):
    """Compute image-level counting metrics for every score threshold."""
    score_thresholds = sorted({float(t) for t in score_thresholds})
    return {
        float(score_thresh): compute_counting_metrics_fast(
            coco_gt=coco_gt,
            pred_list=pred_list,
            score_thresh=float(score_thresh),
            ignore_crowd=ignore_crowd,
        )
        for score_thresh in score_thresholds
    }


def filter_gt_by_category(gt_by_key, category_id: int):
    return {
        key: value
        for key, value in gt_by_key.items()
        if key[1] == int(category_id)
    }


def filter_pred_by_category(pred_by_key, category_id: int):
    return {
        key: value
        for key, value in pred_by_key.items()
        if key[1] == int(category_id)
    }


def compute_per_class_metrics_fast(
    coco_gt: COCO,
    gt_by_key,
    pred_by_key,
    dist_thresh: float = 10.0,
    score_thresh: float = 0.05
):
    """按类别计算 P/R/F1/AP/MLE/NMLE。"""
    cat_ids = sorted(coco_gt.getCatIds())
    cats = coco_gt.loadCats(cat_ids)
    catid_to_name = {int(cat["id"]): cat["name"] for cat in cats}

    per_class_results = {}

    for cat_id in cat_ids:
        cls_gt_by_key = filter_gt_by_category(gt_by_key, int(cat_id))
        cls_total_gt = sum(pack["points"].shape[0] for pack in cls_gt_by_key.values())
        if cls_total_gt == 0:
            continue

        cls_pred_by_key = filter_pred_by_category(pred_by_key, int(cat_id))

        result = match_predictions_at_threshold_fast(
            gt_by_key=cls_gt_by_key,
            pred_by_key=cls_pred_by_key,
            total_gt=cls_total_gt,
            dist_thresh=float(dist_thresh),
            score_thresh=float(score_thresh)
        )

        # AP must use the complete confidence-ranked prediction list rather
        # than the single operating threshold used by P/R/F1 above.
        cls_pred_list = [
            prediction
            for predictions in cls_pred_by_key.values()
            for prediction in predictions
        ]
        result["AP"] = compute_ap_at_threshold_fast(
            gt_by_key=cls_gt_by_key,
            pred_list=cls_pred_list,
            total_gt=cls_total_gt,
            dist_thresh=float(dist_thresh),
        )

        result["category_id"] = int(cat_id)
        result["category_name"] = catid_to_name.get(int(cat_id), str(cat_id))
        per_class_results[str(cat_id)] = result

    return per_class_results


def compute_score_threshold_sweep_fast(
    gt_by_key,
    pred_by_key,
    total_gt: int,
    dist_thresholds: List[float],
    score_thresholds: List[float],
    counting_sweep: Optional[Dict[float, Dict[str, Any]]] = None,
):
    score_thresholds = sorted({float(t) for t in score_thresholds})
    sweep_results = {}

    for tau in dist_thresholds:
        tau = float(tau)
        rows = []
        best_row = None

        for score_thresh in score_thresholds:
            result = match_predictions_at_threshold_fast(
                gt_by_key=gt_by_key,
                pred_by_key=pred_by_key,
                total_gt=total_gt,
                dist_thresh=tau,
                score_thresh=score_thresh,
            )
            counting = (counting_sweep or {}).get(float(score_thresh), {})
            row = {
                "score_thresh": float(score_thresh),
                "TP": result["TP"],
                "FP": result["FP"],
                "FN": result["FN"],
                "Num_Pred": result["num_pred"],
                "Precision": result["Precision"],
                "Recall": result["Recall"],
                "F1": result["F1"],
                "MLE": result["MLE"],
                "NMLE_obj": result["NMLE_obj"],
                "MAE": counting.get("MAE"),
                "RMSE": counting.get("RMSE"),
                "Bias": counting.get("Bias"),
                "Mean_Pred_Count": counting.get("Mean_Pred_Count"),
                "Total_Pred_Count": counting.get("Total_Pred_Count"),
            }
            rows.append(row)

            if best_row is None or row["F1"] > best_row["F1"]:
                best_row = row

        sweep_results[str(tau)] = {
            "rows": rows,
            "best_f1": best_row,
        }

    return sweep_results


def print_score_stats(score_stats):
    print("==============================")
    print("Prediction Score Stats")
    print("==============================")
    print(f"Num predictions: {score_stats['num_predictions']}")
    if score_stats["num_predictions"] == 0:
        print("==============================\n")
        return

    print(f"Min/Max:         {score_stats['min']:.4f} / {score_stats['max']:.4f}")
    print(f"Mean/Std:        {score_stats['mean']:.4f} / {score_stats['std']:.4f}")
    print(f"P50/P75:         {score_stats['p50']:.4f} / {score_stats['p75']:.4f}")
    print(f"P90/P95/P99:     {score_stats['p90']:.4f} / {score_stats['p95']:.4f} / {score_stats['p99']:.4f}")
    print("==============================\n")


def print_score_sweep(sweep_results):
    print("==============================")
    print("Score Threshold Sweep")
    print("==============================")

    for tau, pack in sweep_results.items():
        best = pack["best_f1"]
        print(f"Distance threshold: {tau} px")
        if best is None:
            print("  No valid sweep result\n")
            continue

        print(
            "  Best F1: "
            f"score={best['score_thresh']:.3f}, "
            f"P={best['Precision']:.4f}, "
            f"R={best['Recall']:.4f}, "
            f"F1={best['F1']:.4f}, "
            f"TP={best['TP']}, FP={best['FP']}, FN={best['FN']}, "
            f"Pred={best['Num_Pred']}"
        )
        print("  Sweep rows:")
        for row in pack["rows"]:
            mae = row.get("MAE")
            rmse = row.get("RMSE")
            count_text = ""
            if mae is not None and rmse is not None:
                count_text = f" MAE={mae:.4f} RMSE={rmse:.4f}"
            print(
                f"    score={row['score_thresh']:.3f} | "
                f"P={row['Precision']:.4f} R={row['Recall']:.4f} "
                f"F1={row['F1']:.4f} Pred={row['Num_Pred']}"
                f"{count_text}"
            )
        print("")

    print("==============================\n")


def print_threshold_result(tau, match_result, ap):
    print(f"========== Distance threshold: {tau} px ==========")
    print(f"TP:           {match_result['TP']}")
    print(f"FP:           {match_result['FP']}")
    print(f"FN:           {match_result['FN']}")
    print(f"Num GT:       {match_result['num_gt']}")
    print(f"Num Pred:     {match_result['num_pred']}")
    print(f"Precision:    {match_result['Precision']:.4f}")
    print(f"Recall:       {match_result['Recall']:.4f}")
    print(f"F1:           {match_result['F1']:.4f}")
    print(f"MLE(px):      {match_result['MLE']:.4f}" if match_result["MLE"] is not None else "MLE(px):      None")
    print(f"NMLE_obj:     {match_result['NMLE_obj']:.4f}" if match_result["NMLE_obj"] is not None else "NMLE_obj:     None")
    print(f"AP@{tau}:        {ap:.4f}\n")


def _excel_col_name(index: int) -> str:
    name = ""
    while index > 0:
        index, rem = divmod(index - 1, 26)
        name = chr(65 + rem) + name
    return name


def _excel_cell_xml(row_idx: int, col_idx: int, value: Any) -> str:
    ref = f"{_excel_col_name(col_idx)}{row_idx}"
    if value is None:
        return f'<c r="{ref}"/>'

    if isinstance(value, np.integer):
        value = int(value)
    elif isinstance(value, np.floating):
        value = float(value)

    if isinstance(value, bool):
        return f'<c r="{ref}" t="b"><v>{1 if value else 0}</v></c>'
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f'<c r="{ref}"><v>{value}</v></c>'

    text = xml_escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def _sheet_xml(rows: List[List[Any]]) -> str:
    widths = []
    xml_rows = []
    for row_idx, row in enumerate(rows, start=1):
        for column, value in enumerate(row):
            if column == len(widths):
                widths.append(12)
            if value is not None and not isinstance(value, (int, float, np.number)):
                widths[column] = max(widths[column], min(56, len(str(value)) + 3))
        cells = [_excel_cell_xml(row_idx, col_idx, value) for col_idx, value in enumerate(row, start=1)]
        xml_rows.append(f'<row r="{row_idx}">{"".join(cells)}</row>')
    columns = "".join(
        f'<col min="{index}" max="{index}" width="{width}" customWidth="1"/>'
        for index, width in enumerate(widths, start=1)
    )
    column_xml = f"<cols>{columns}</cols>" if columns else ""
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'{column_xml}<sheetData>{"".join(xml_rows)}</sheetData>'
        '</worksheet>'
    )


def _safe_sheet_name(name: str, used_names: set) -> str:
    invalid = set('[]:*?/\\')
    safe = "".join("_" if ch in invalid else ch for ch in str(name)).strip() or "Sheet"
    safe = safe[:31]
    base = safe
    suffix = 1
    while safe in used_names:
        suffix_text = f"_{suffix}"
        safe = f"{base[:31 - len(suffix_text)]}{suffix_text}"
        suffix += 1
    used_names.add(safe)
    return safe


def save_simple_xlsx(save_path: str, sheets: List[Tuple[str, List[List[Any]]]]):
    """Write an xlsx workbook using only the Python standard library."""
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    used_names = set()
    sheet_names = [_safe_sheet_name(name, used_names) for name, _ in sheets]

    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
    ]
    for idx in range(1, len(sheets) + 1):
        content_types.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    content_types.append("</Types>")

    workbook_sheets = []
    workbook_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
    ]
    for idx, sheet_name in enumerate(sheet_names, start=1):
        workbook_sheets.append(
            f'<sheet name="{xml_escape(sheet_name)}" sheetId="{idx}" r:id="rId{idx}"/>'
        )
        workbook_rels.append(
            f'<Relationship Id="rId{idx}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )
    workbook_rels.append("</Relationships>")

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{"".join(workbook_sheets)}</sheets>'
        '</workbook>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        '</Relationships>'
    )

    with zipfile.ZipFile(save_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", "".join(workbook_rels))
        for idx, (_, rows) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", _sheet_xml(rows))


def _summary_excel_rows(results: Dict[str, Any]) -> List[List[Any]]:
    rows = [["section", "key", "value"]]
    for key, value in results.get("config", {}).items():
        rows.append(["config", key, value])
    for key, value in results.get("summary", {}).items():
        rows.append(["summary", key, value])
    fixed = results.get("fixed_score")
    for key, value in results.get("counting", {}).items():
        rows.append(["counting_best_mean_f1" if fixed else "counting_fixed_score", key, value])
    if fixed:
        for key, value in fixed["counting"].items():
            rows.append(["counting_fixed_score", key, value])
    return rows


def _per_threshold_excel_rows(
    results: Dict[str, Any], fixed_score: bool = False
) -> List[List[Any]]:
    headers = [
        "distance_threshold", "TP", "FP", "FN", "num_gt", "num_pred",
        "Precision", "Recall", "F1", "MLE", "NMLE_obj", "AP",
    ]
    rows = [headers]
    per_threshold = results.get("per_threshold", {})
    if fixed_score:
        fixed = results["fixed_score"]
        rows = [headers[:1] + ["score_thresh"] + headers[1:]]
        for tau, metrics in fixed["per_threshold"].items():
            # AP ranks the entire saved prediction set at either operating point.
            values = {**metrics, "AP": per_threshold[tau]["AP"]}
            rows.append([float(tau), fixed["score_thresh"]] + [values.get(key) for key in headers[1:]])
    else:
        for tau, metrics in per_threshold.items():
            rows.append([float(tau)] + [metrics.get(key) for key in headers[1:]])
    return rows


def _score_sweep_excel_rows(results: Dict[str, Any], pr_only: bool = False) -> List[List[Any]]:
    if pr_only:
        headers = [
            "distance_threshold", "score_thresh", "Recall", "Precision",
            "F1", "MAE", "RMSE", "Num_Pred", "TP", "FP", "FN",
        ]
    else:
        headers = [
            "distance_threshold", "score_thresh", "TP", "FP", "FN", "Num_Pred",
            "Precision", "Recall", "F1", "MLE", "NMLE_obj",
            "MAE", "RMSE", "Bias", "Mean_Pred_Count", "Total_Pred_Count",
        ]
    rows = [headers]
    for tau, pack in results.get("score_sweep", {}).items():
        for row in pack.get("rows", []):
            if pr_only:
                rows.append([
                    tau,
                    row.get("score_thresh"),
                    row.get("Recall"),
                    row.get("Precision"),
                    row.get("F1"),
                    row.get("MAE"),
                    row.get("RMSE"),
                    row.get("Num_Pred"),
                    row.get("TP"),
                    row.get("FP"),
                    row.get("FN"),
                ])
            else:
                rows.append([tau] + [row.get(key) for key in headers[1:]])
    return rows


def _counting_sweep_excel_rows(results: Dict[str, Any]) -> List[List[Any]]:
    headers = [
        "score_thresh", "MAE", "MSE", "RMSE", "Bias", "rMAE", "rRMSE",
        "Mean_GT_Count", "Mean_Pred_Count", "Total_GT_Count",
        "Total_Pred_Count", "num_images",
    ]
    rows = [headers]
    for score_thresh, metrics in results.get("counting_sweep", {}).items():
        rows.append([score_thresh] + [metrics.get(key) for key in headers[1:]])
    return rows


def _score_stats_excel_rows(results: Dict[str, Any]) -> List[List[Any]]:
    rows = [["key", "value"]]
    for key, value in results.get("score_stats", {}).items():
        rows.append([key, value])
    return rows


def _per_class_excel_rows(results: Dict[str, Any]) -> List[List[Any]]:
    headers = [
        "distance_threshold", "category_id", "category_name", "TP", "FP", "FN",
        "num_gt", "num_pred", "Precision", "Recall", "F1", "AP", "MLE", "NMLE_obj",
    ]
    rows = [headers]
    for tau, class_pack in results.get("per_class", {}).items():
        for _, metrics in class_pack.items():
            rows.append([tau] + [metrics.get(key) for key in headers[1:]])
    return rows


def save_eval_excel(results: Dict[str, Any], excel_save_path: str):
    sheets = [
        ("summary", _summary_excel_rows(results)),
        ("per_threshold", _per_threshold_excel_rows(results)),
    ]
    if results.get("fixed_score"):
        sheets.append(("fixed_score", _per_threshold_excel_rows(results, fixed_score=True)))
    sheets.extend([
        ("score_sweep", _score_sweep_excel_rows(results, pr_only=False)),
        ("PR_curve", _score_sweep_excel_rows(results, pr_only=True)),
        ("counting_sweep", _counting_sweep_excel_rows(results)),
        ("score_stats", _score_stats_excel_rows(results)),
    ])
    if results.get("per_class"):
        sheets.append(("per_class", _per_class_excel_rows(results)))
    save_simple_xlsx(excel_save_path, sheets)


def evaluate_point_detection(eval_cfg):
    dist_thresholds = getattr(
        eval_cfg,
        "dist_thresholds",
        getattr(eval_cfg, "distance_thresholds", [5.0, 10.0, 20.0]),
    )
    score_thresh = float(getattr(eval_cfg, "score_thresh", 0.25))
    ignore_crowd = bool(getattr(eval_cfg, "ignore_crowd", True))
    eval_per_class = bool(getattr(eval_cfg, "eval_per_class", False))
    save_excel = bool(getattr(eval_cfg, "save_excel", True))
    default_excel_path = os.path.splitext(eval_cfg.save_path)[0] + ".xlsx"
    excel_save_path = getattr(eval_cfg, "excel_save_path", default_excel_path)
    score_sweep_thresholds = sorted({
        float(t)
        for t in getattr(eval_cfg, "score_sweep_thresholds", [score_thresh])
    } | {float(score_thresh)})

    coco_gt = COCO(eval_cfg.ann_file)

    gt_by_key, total_gt_points, img_ids = load_gt_from_coco_fast(
        coco_gt=coco_gt,
        ignore_crowd=ignore_crowd
    )

    pred_list, pred_by_key = load_predictions_fast(eval_cfg.pred_file)
    score_stats = compute_prediction_score_stats(pred_list)

    print("\n==============================")
    print("Center Point Detection Metrics")
    print("==============================")
    print(f"GT annotation:       {eval_cfg.ann_file}")
    print(f"Prediction:          {eval_cfg.pred_file}")
    print(f"Save path:           {eval_cfg.save_path}")
    print(f"Score threshold:     {score_thresh}")
    print(f"Distance thresholds: {dist_thresholds}")
    print(f"Ignore crowd:        {ignore_crowd}")
    print("==============================\n")
    print(f"GT center points:    {total_gt_points}")
    print(f"Pred center points:  {len(pred_list)}\n")
    print_score_stats(score_stats)

    results = {
        "config": {
            "ann_file": eval_cfg.ann_file,
            "pred_file": eval_cfg.pred_file,
            "score_thresh": score_thresh,
            "dist_thresholds": dist_thresholds,
            "ignore_crowd": ignore_crowd,
            "excel_save_path": excel_save_path if save_excel else None,
        },
        "per_threshold": {},
        "summary": {},
        "counting": {},
        "counting_sweep": {},
        "per_class": {},
        "score_stats": score_stats,
        "score_sweep": {}
    }

    ap_values = []

    # 多距离阈值评价
    for tau in dist_thresholds:
        tau = float(tau)

        match_result = match_predictions_at_threshold_fast(
            gt_by_key=gt_by_key,
            pred_by_key=pred_by_key,
            total_gt=total_gt_points,
            dist_thresh=tau,
            score_thresh=score_thresh
        )

        ap = compute_ap_at_threshold_fast(
            gt_by_key=gt_by_key,
            pred_list=pred_list,
            total_gt=total_gt_points,
            dist_thresh=tau
        )

        match_result["AP"] = ap
        results["per_threshold"][str(tau)] = match_result
        ap_values.append(ap)

        print_threshold_result(tau, match_result, ap)

    mAP = float(np.mean(ap_values)) if len(ap_values) > 0 else 0.0

    counting_result = compute_counting_metrics_fast(
        coco_gt=coco_gt,
        pred_list=pred_list,
        score_thresh=score_thresh,
        ignore_crowd=ignore_crowd
    )

    results["summary"]["mAP"] = mAP
    results["counting"] = counting_result

    counting_sweep_raw = compute_counting_sweep_fast(
        coco_gt=coco_gt,
        pred_list=pred_list,
        score_thresholds=score_sweep_thresholds,
        ignore_crowd=ignore_crowd,
    )
    results["counting_sweep"] = {
        str(float(score)): metrics
        for score, metrics in counting_sweep_raw.items()
    }

    print("==============================")
    print("Summary")
    print("==============================")
    print(f"mAP:              {mAP:.4f}")
    print("")
    print("Counting Metrics")
    print("------------------------------")
    print(f"MAE:              {counting_result['MAE']:.4f}")
    print(f"MSE:              {counting_result['MSE']:.4f}")
    print(f"RMSE:             {counting_result['RMSE']:.4f}")
    print(f"Bias:             {counting_result['Bias']:.4f}")
    print(f"rMAE:             {counting_result['rMAE']:.4f}")
    print(f"rRMSE:            {counting_result['rRMSE']:.4f}")
    print(f"Mean GT Count:    {counting_result['Mean_GT_Count']:.4f}")
    print(f"Mean Pred Count:  {counting_result['Mean_Pred_Count']:.4f}")
    print(f"Total GT Count:   {counting_result['Total_GT_Count']}")
    print(f"Total Pred Count: {counting_result['Total_Pred_Count']}")
    print("==============================\n")

    # 按类别评价
    if getattr(eval_cfg, "enable_score_sweep", False):
        sweep_results = compute_score_threshold_sweep_fast(
            gt_by_key=gt_by_key,
            pred_by_key=pred_by_key,
            total_gt=total_gt_points,
            dist_thresholds=dist_thresholds,
            score_thresholds=score_sweep_thresholds,
            counting_sweep=counting_sweep_raw,
        )
        results["score_sweep"] = sweep_results
        print_score_sweep(sweep_results)

    if eval_per_class:
        print("Per-class results")
        print("==============================")

        for per_class_tau in dist_thresholds:
            tau = float(per_class_tau)

            per_class_results = compute_per_class_metrics_fast(
                coco_gt=coco_gt,
                gt_by_key=gt_by_key,
                pred_by_key=pred_by_key,
                dist_thresh=tau,
                score_thresh=score_thresh
            )

            results["per_class"][str(tau)] = per_class_results

            print(f"Per-class results @ {tau}px")
            print("--------------------------------")

            for _, res in per_class_results.items():
                mle_str = "None" if res["MLE"] is None else f"{res['MLE']:.4f}"
                nmle_str = "None" if res["NMLE_obj"] is None else f"{res['NMLE_obj']:.4f}"

                print(
                    f"{res['category_name']:>15s} | "
                    f"P={res['Precision']:.4f} "
                    f"R={res['Recall']:.4f} "
                    f"F1={res['F1']:.4f} "
                    f"MLE={mle_str} "
                    f"NMLE={nmle_str}"
                )

            print("")

    # 保存结果
    save_dir = os.path.dirname(eval_cfg.save_path)
    if save_dir != "":
        os.makedirs(save_dir, exist_ok=True)

    with open(eval_cfg.save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    if save_excel:
        save_eval_excel(results, excel_save_path)

    print("Evaluation results saved")
    print(f"保存路径: {eval_cfg.save_path}")

    if save_excel:
        print(f"Excel 保存路径: {excel_save_path}")

    return results


def group_predictions(
    predictions: Iterable[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[int, int], List[Dict[str, Any]]]]:
    pred_list: List[Dict[str, Any]] = []
    pred_by_key: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        item = {
            "image_id": int(prediction["image_id"]),
            "category_id": int(prediction["category_id"]),
            "x": float(prediction["x"]),
            "y": float(prediction["y"]),
            "score": float(prediction["score"]),
        }
        pred_list.append(item)
        pred_by_key[(item["image_id"], item["category_id"])].append(item)
    for group in pred_by_key.values():
        group.sort(key=lambda item: item["score"], reverse=True)
    return pred_list, pred_by_key


def _selected_image_ids(coco_gt: COCO, max_images: Optional[int]) -> List[int]:
    image_ids = sorted(int(value) for value in coco_gt.getImgIds())
    if max_images is not None:
        image_ids = image_ids[: max(0, int(max_images))]
    return image_ids


def _filter_ground_truth(
    gt_by_key: Dict[Tuple[int, int], Dict[str, np.ndarray]],
    image_ids: Sequence[int],
) -> Tuple[Dict[Tuple[int, int], Dict[str, np.ndarray]], int]:
    image_id_set = set(int(value) for value in image_ids)
    filtered = {
        key: value
        for key, value in gt_by_key.items()
        if int(key[0]) in image_id_set
    }
    total_gt = int(sum(pack["points"].shape[0] for pack in filtered.values()))
    return filtered, total_gt


def compute_counting_metrics(
    coco_gt: COCO,
    pred_list: Sequence[Dict[str, Any]],
    image_ids: Sequence[int],
    score_thresh: float,
    ignore_crowd: bool,
) -> Dict[str, Any]:
    image_ids = [int(value) for value in image_ids]
    gt_counts = {image_id: 0 for image_id in image_ids}
    pred_counts = {image_id: 0 for image_id in image_ids}

    for image_id in image_ids:
        annotations = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[image_id]))
        if ignore_crowd:
            annotations = [
                annotation
                for annotation in annotations
                if int(annotation.get("iscrowd", 0)) == 0
            ]
        gt_counts[image_id] = sum(
            1
            for annotation in annotations
            if len(annotation.get("bbox", [])) == 4
            and float(annotation["bbox"][2]) > 0
            and float(annotation["bbox"][3]) > 0
        )

    for prediction in pred_list:
        image_id = int(prediction["image_id"])
        if (
            image_id in pred_counts
            and float(prediction["score"]) >= float(score_thresh)
        ):
            pred_counts[image_id] += 1

    gt = np.asarray([gt_counts[value] for value in image_ids], dtype=np.float32)
    pred = np.asarray([pred_counts[value] for value in image_ids], dtype=np.float32)
    errors = pred - gt
    mae = float(np.mean(np.abs(errors))) if errors.size else 0.0
    mse = float(np.mean(errors ** 2)) if errors.size else 0.0
    rmse = float(np.sqrt(mse))
    mean_gt = float(np.mean(gt)) if gt.size else 0.0
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "Bias": float(np.mean(errors)) if errors.size else 0.0,
        "rMAE": mae / max(mean_gt, 1e-12),
        "rRMSE": rmse / max(mean_gt, 1e-12),
        "Mean_GT_Count": mean_gt,
        "Mean_Pred_Count": float(np.mean(pred)) if pred.size else 0.0,
        "Total_GT_Count": int(gt.sum()),
        "Total_Pred_Count": int(pred.sum()),
        "num_images": len(image_ids),
    }


def evaluate_prediction_set(
    coco_gt: COCO,
    predictions: Sequence[Dict[str, Any]],
    dist_thresholds: Sequence[float],
    score_thresholds: Sequence[float],
    fixed_score_thresh: float,
    ignore_crowd: bool = True,
    max_images: Optional[int] = None,
    eval_per_class: bool = False,
) -> Dict[str, Any]:
    dist_thresholds = sorted({float(value) for value in dist_thresholds})
    score_thresholds = sorted({float(value) for value in score_thresholds})
    if not dist_thresholds:
        raise ValueError("dist_thresholds cannot be empty")
    if not score_thresholds:
        raise ValueError("score_thresholds cannot be empty")

    image_ids = _selected_image_ids(coco_gt, max_images)
    image_id_set = set(image_ids)
    predictions = [
        prediction
        for prediction in predictions
        if int(prediction["image_id"]) in image_id_set
    ]
    pred_list, pred_by_key = group_predictions(predictions)

    all_gt, _, _ = load_gt_from_coco_fast(
        coco_gt=coco_gt,
        ignore_crowd=bool(ignore_crowd),
    )
    gt_by_key, total_gt = _filter_ground_truth(all_gt, image_ids)

    counting_sweep = {
        threshold: compute_counting_metrics(
            coco_gt,
            pred_list,
            image_ids,
            threshold,
            bool(ignore_crowd),
        )
        for threshold in score_thresholds
    }
    score_sweep = compute_score_threshold_sweep_fast(
        gt_by_key=gt_by_key,
        pred_by_key=pred_by_key,
        total_gt=total_gt,
        dist_thresholds=dist_thresholds,
        score_thresholds=score_thresholds,
        counting_sweep=counting_sweep,
    )

    global_rows = []
    best_row = None
    for score_thresh in score_thresholds:
        per_distance = {}
        f1_values = []
        precision_values = []
        recall_values = []
        for distance in dist_thresholds:
            metrics = match_predictions_at_threshold_fast(
                gt_by_key=gt_by_key,
                pred_by_key=pred_by_key,
                total_gt=total_gt,
                dist_thresh=distance,
                score_thresh=score_thresh,
            )
            per_distance[str(distance)] = metrics
            f1_values.append(float(metrics["F1"]))
            precision_values.append(float(metrics["Precision"]))
            recall_values.append(float(metrics["Recall"]))

        row = {
            "score_thresh": float(score_thresh),
            "mean_f1": float(np.mean(f1_values)),
            "mean_precision": float(np.mean(precision_values)),
            "mean_recall": float(np.mean(recall_values)),
            "per_threshold": per_distance,
        }
        global_rows.append(row)
        row_key = (
            row["mean_f1"],
            row["mean_recall"],
            row["mean_precision"],
            -row["score_thresh"],
        )
        if best_row is None or row_key > best_row["_selection_key"]:
            best_row = dict(row)
            best_row["_selection_key"] = row_key

    best_row.pop("_selection_key", None)
    selected_score = float(best_row["score_thresh"])
    ap_by_distance = {
        str(distance): compute_ap_at_threshold_fast(
            gt_by_key=gt_by_key,
            pred_list=pred_list,
            total_gt=total_gt,
            dist_thresh=distance,
        )
        for distance in dist_thresholds
    }

    selected_per_threshold = {}
    for distance in dist_thresholds:
        metrics = dict(best_row["per_threshold"][str(distance)])
        metrics["AP"] = float(ap_by_distance[str(distance)])
        selected_per_threshold[str(distance)] = metrics

    fixed_per_threshold = {
        str(distance): match_predictions_at_threshold_fast(
            gt_by_key=gt_by_key,
            pred_by_key=pred_by_key,
            total_gt=total_gt,
            dist_thresh=distance,
            score_thresh=float(fixed_score_thresh),
        )
        for distance in dist_thresholds
    }
    selected_counting = compute_counting_metrics(
        coco_gt,
        pred_list,
        image_ids,
        selected_score,
        bool(ignore_crowd),
    )
    fixed_counting = compute_counting_metrics(
        coco_gt,
        pred_list,
        image_ids,
        float(fixed_score_thresh),
        bool(ignore_crowd),
    )

    per_class = {}
    if eval_per_class:
        for distance in dist_thresholds:
            per_class[str(distance)] = compute_per_class_metrics_fast(
                coco_gt=coco_gt,
                gt_by_key=gt_by_key,
                pred_by_key=pred_by_key,
                dist_thresh=distance,
                score_thresh=selected_score,
            )

    return {
        "config": {
            "dist_thresholds": dist_thresholds,
            "score_thresholds": score_thresholds,
            "fixed_score_thresh": float(fixed_score_thresh),
            "ignore_crowd": bool(ignore_crowd),
            "max_images": max_images,
        },
        "summary": {
            "selection_metric": "mean_f1",
            "best_mean_f1": float(best_row["mean_f1"]),
            "selected_score_thresh": selected_score,
            "mean_precision": float(best_row["mean_precision"]),
            "mean_recall": float(best_row["mean_recall"]),
            "mAP": float(np.mean(list(ap_by_distance.values()))),
            "num_images": len(image_ids),
            "num_gt": int(total_gt),
            "num_predictions_saved": len(pred_list),
        },
        "best_mean_f1": best_row,
        "global_score_sweep": global_rows,
        "score_sweep": score_sweep,
        "per_threshold": selected_per_threshold,
        "fixed_score": {
            "score_thresh": float(fixed_score_thresh),
            "per_threshold": fixed_per_threshold,
            "counting": fixed_counting,
        },
        "counting": selected_counting,
        "counting_sweep": {
            str(threshold): value
            for threshold, value in counting_sweep.items()
        },
        "score_stats": compute_prediction_score_stats(pred_list),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recompute PCPNet metrics from saved center-point predictions."
    )
    parser.add_argument("--ann-file", required=True, type=Path, help="COCO annotation JSON")
    parser.add_argument("--pred-file", required=True, type=Path, help="Center-point prediction JSON")
    parser.add_argument("--output", type=Path, default=Path("recomputed_metrics.json"))
    parser.add_argument(
        "--excel-output", type=Path,
        help="Excel report path (default: the JSON output path with an .xlsx extension)",
    )
    parser.add_argument("--dist-thresholds", nargs="+", type=float, default=[5.0, 10.0, 20.0])
    parser.add_argument(
        "--score-thresholds",
        nargs="+",
        type=float,
        default=[i / 100 for i in range(5, 100, 5)],
        help="Confidence threshold sweep for selecting the best mean F1",
    )
    parser.add_argument(
        "--fixed-score-thresh", type=float, default=0.30,
        help="Confidence threshold for the fixed operating point (default: 0.30)",
    )
    parser.add_argument("--include-crowd", action="store_true", help="Include iscrowd annotations")
    parser.add_argument("--max-images", type=int, help="Evaluate only the first N sorted image IDs")
    parser.add_argument("--eval-per-class", action="store_true", help="Also report per-category metrics")
    args = parser.parse_args()

    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be a positive integer")
    if any(not math.isfinite(d) or d <= 0 for d in args.dist_thresholds):
        parser.error("--dist-thresholds must be positive and finite")
    if any(not 0 <= s <= 1 for s in [args.fixed_score_thresh, *args.score_thresholds]):
        parser.error("confidence thresholds must be between 0 and 1")
    excel_output = args.excel_output or args.output.with_suffix(".xlsx")
    if excel_output.suffix.lower() != ".xlsx":
        parser.error("--excel-output must have an .xlsx extension")
    input_paths = (args.ann_file, args.pred_file)
    for path in input_paths:
        if not path.is_file():
            parser.error(f"input file not found: {path}")

    try:
        for output, protected_paths in (
            (args.output, input_paths),
            (excel_output, (*input_paths, args.output)),
        ):
            for path in protected_paths:
                if output.resolve() == path.resolve() or (
                    output.exists() and path.exists() and output.samefile(path)
                ):
                    parser.error("JSON and Excel outputs must be different from each other and the inputs")
        with args.pred_file.open(encoding="utf-8-sig") as handle:
            predictions = json.load(handle)
        if not isinstance(predictions, list):
            parser.error("prediction JSON must contain a list of prediction objects")
        results = evaluate_prediction_set(
            coco_gt=COCO(str(args.ann_file)),
            predictions=predictions,
            dist_thresholds=args.dist_thresholds,
            score_thresholds=args.score_thresholds,
            fixed_score_thresh=args.fixed_score_thresh,
            ignore_crowd=not args.include_crowd,
            max_images=args.max_images,
            eval_per_class=args.eval_per_class,
        )
        results["config"].update(ann_file=str(args.ann_file), pred_file=str(args.pred_file))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        save_eval_excel(results, str(excel_output))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))

    summary = results["summary"]
    fixed = results["fixed_score"]
    print(f"Images: {summary['num_images']} | GT: {summary['num_gt']} | "
          f"Saved predictions: {summary['num_predictions_saved']}")
    for distance, row in results["per_threshold"].items():
        mle = fixed["per_threshold"][distance]["MLE"]
        mle_text = f"{mle:.4f} px" if mle is not None else "N/A"
        print(f"AP@{float(distance):g}px: {row['AP']:.4f} | "
              f"MLE@{float(distance):g}px (fixed score): {mle_text}")
    print(f"Mean AP: {summary['mAP']:.4f}")
    print(f"Counting at score {args.fixed_score_thresh:g}: "
          f"MAE={fixed['counting']['MAE']:.4f} | RMSE={fixed['counting']['RMSE']:.4f}")
    print(f"Best mean F1: {summary['best_mean_f1']:.4f} "
          f"at score {summary['selected_score_thresh']:g}")
    print(f"JSON metrics saved to {args.output}")
    print(f"Excel metrics saved to {excel_output}")


if __name__ == "__main__":
    main()
