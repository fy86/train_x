# infer_binary.py
# XGBoost GPU 原生二分类一次性全量推理（ID对齐 + 温度校准 + CSV输出 + 自动评估）

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
import torch
import xgboost as xgb
from scipy.stats import rankdata


def parse_args():
    parser = argparse.ArgumentParser(description="XGBoost GPU 二分类一次性全量推理（含自动评估）")
    parser.add_argument("--infer", type=Path, default=Path("./data_binary/infer.parquet"))
    parser.add_argument("--output", type=Path, default=Path("./data_binary/predictions.csv"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("./artifacts_binary"))
    parser.add_argument(
        "--with-p0",
        action="store_true",
        help="同时输出 p0 和 p1 两列（默认仅输出正类概率 p1）",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="混淆矩阵主分类阈值（默认 0.50，同时会自动打印多阈值对比表）",
    )
    parser.add_argument(
        "--group-col",
        type=str,
        default="id1",
        help="计算截面 Mean AUC 的分组列名（默认 id1，例如日期列；设为空字符串可关闭）",
    )
    return parser.parse_args()


# =========================================================
# 评估工具（零额外依赖）
# =========================================================
def _compute_roc_auc(probs: np.ndarray, y_true: np.ndarray) -> float:
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(probs, method="average")
    return float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _compute_pr_auc(probs: np.ndarray, y_true: np.ndarray) -> float:
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0 or n_pos == len(y_true):
        return float("nan")
    order = np.argsort(-probs, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = probs[order]
    distinct_idx = np.where(np.diff(p_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs).astype(np.float64) - tps
    precisions = tps / (tps + fps)
    recalls = tps / float(n_pos)
    recall_diffs = np.diff(np.r_[0.0, recalls])
    return float(np.sum(recall_diffs * precisions))


def _threshold_metrics(probs: np.ndarray, y_true: np.ndarray, thr: float) -> Dict[str, float]:
    pred = probs >= thr
    pos_true = y_true == 1
    tp = int(np.sum(pred & pos_true))
    fp = int(np.sum(pred & (~pos_true)))
    tn = int(np.sum((~pred) & (~pos_true)))
    fn = int(np.sum((~pred) & pos_true))

    n = len(y_true)
    pred_pos_rate = (tp + fp) / n if n > 0 else float("nan")
    acc = (tp + tn) / n if n > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    if np.isnan(prec) or np.isnan(rec) or (prec + rec) == 0.0:
        f1 = float("nan")
    else:
        f1 = 2.0 * prec * rec / (prec + rec)

    return {
        "thr": thr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "pred_pos_rate": pred_pos_rate,
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "spec": spec,
        "f1": f1,
    }


def _compute_group_auc(
    probs: np.ndarray, y_true: np.ndarray, groups: np.ndarray
) -> Tuple[int, float, float, float, float]:
    """按截面（例如日期 id1）分组计算 Mean AUC"""
    order = np.argsort(groups, kind="mergesort")
    g_sorted = groups[order]
    p_sorted = probs[order]
    y_sorted = y_true[order]

    _, start_idx = np.unique(g_sorted, return_index=True)
    end_idx = np.r_[start_idx[1:], len(g_sorted)]

    aucs = []
    for s, e in zip(start_idx, end_idx):
        if e - s < 2:
            continue
        auc = _compute_roc_auc(p_sorted[s:e], y_sorted[s:e])
        if not np.isnan(auc):
            aucs.append(auc)

    if not aucs:
        return 0, float("nan"), float("nan"), float("nan"), float("nan")

    arr = np.asarray(aucs, dtype=np.float64)
    return (
        len(aucs),
        float(np.mean(arr)),
        float(np.std(arr)),
        float(np.median(arr)),
        float(np.mean(arr > 0.5)),
    )


def print_evaluation_report(
    p1: np.ndarray,
    y_true: np.ndarray,
    main_thr: float,
    train_pos_rate: Optional[float] = None,
    group_values: Optional[np.ndarray] = None,
    group_col_name: Optional[str] = None,
):
    probs = np.asarray(p1, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int32)
    n = len(y)
    base_pos_rate = float(np.mean(y))

    # 1) 总体概率与排序指标
    p_clip = np.clip(probs, 1e-7, 1.0 - 1e-7)
    logloss = float(-np.mean(y * np.log(p_clip) + (1 - y) * np.log(1.0 - p_clip)))
    brier = float(np.mean((probs - y) ** 2))
    roc_auc = _compute_roc_auc(probs, y)
    pr_auc = _compute_pr_auc(probs, y)

    print("\n" + "=" * 78)
    print(f"[Eval] 检测到有效标签 {n:,} 行 (真实正样本率 PosRate = {base_pos_rate:.4%})，开始评估:")
    print(
        f"  总体指标 | LogLoss={logloss:.5f} | Brier={brier:.6f} | "
        f"ROC-AUC={roc_auc:.5f} | PR-AUC={pr_auc:.5f}"
    )

    # 2) 按截面分组的 Mean AUC（如按日期 id1）
    if group_values is not None and group_col_name:
        n_g, mean_auc, std_auc, med_auc, win_ratio = _compute_group_auc(probs, y, group_values)
        if n_g >= 2:
            print(
                f"  截面指标 ({group_col_name}, 有效截面={n_g}) | "
                f"Mean AUC={mean_auc:.5f} ± {std_auc:.5f} | "
                f"Median={med_auc:.5f} | AUC>0.5 占比={win_ratio:.2%}"
            )

    # 3) 主阈值混淆矩阵
    m = _threshold_metrics(probs, y, main_thr)
    print(f"\n  [主阈值 thr={main_thr:.4f} 混淆矩阵与分类指标]")
    print(f"    TP={m['tp']:>8,} | FP={m['fp']:>8,}   (预测为正: {m['tp'] + m['fp']:,}, 占比 {m['pred_pos_rate']:.2%})")
    print(f"    FN={m['fn']:>8,} | TN={m['tn']:>8,}   (预测为负: {m['tn'] + m['fn']:,}, 占比 {1.0 - m['pred_pos_rate']:.2%})")
    print(
        f"    Accuracy(准确率)={m['acc']:.4%} | Precision(精确率/胜率)={m['prec']:.4%} | "
        f"Recall(召回率)={m['rec']:.4%} | Specificity(特异度)={m['spec']:.4%} | F1={m['f1']:.5f}"
    )

    # 4) 多阈值对比表（包含常用阈值 + 中位数 P50 + 训练先验）
    cand_thrs: List[Tuple[float, str]] = [
        (0.40, "0.40"),
        (0.45, "0.45"),
        (float(np.median(probs)), "P50(中位数)"),
        (0.50, "0.50"),
        (0.55, "0.55"),
        (0.60, "0.60"),
    ]
    if train_pos_rate is not None:
        cand_thrs.append((float(train_pos_rate), "TrainPrior"))
    if all(abs(main_thr - t) > 1e-6 for t, _ in cand_thrs):
        cand_thrs.append((main_thr, "Custom"))
    cand_thrs.sort(key=lambda x: x[0])

    print("\n  [多阈值分类表现对比]")
    print(
        f"    {'Threshold':>10s}  {'说明':<11s}  {'预测正占比':>9s}  "
        f"{'Accuracy':>9s}  {'Precision':>9s}  {'Recall':>9s}  {'F1':>8s}"
    )
    print("    " + "-" * 72)
    for thr, tag in cand_thrs:
        r = _threshold_metrics(probs, y, thr)
        print(
            f"    {thr:10.4f}  {tag:<11s}  {r['pred_pos_rate']:9.2%}  "
            f"{r['acc']:9.4%}  {r['prec']:9.4%}  {r['rec']:9.4%}  {r['f1']:8.5f}"
        )

    # 5) 10 分位单调性与校准表（从低到高分为 10 组）
    order = np.argsort(probs, kind="mergesort")
    bins = np.array_split(order, 10)
    print("\n  [10 分位预测概率 vs 真实胜率（检验单调性与校准度）]")
    print(
        f"    {'分位':>4s}  {'样本数':>7s}  {'p1 区间':^19s}  "
        f"{'预测均值':>9s}  {'真实胜率':>9s}  {'差值(真-预)':>10s}  {'Lift':>6s}"
    )
    print("    " + "-" * 72)
    decile_rates = []
    for idx_b, b_idx in enumerate(bins, start=1):
        pb = probs[b_idx]
        yb = y[b_idx]
        mean_p = float(np.mean(pb))
        real_r = float(np.mean(yb))
        decile_rates.append(real_r)
        lift = real_r / base_pos_rate if base_pos_rate > 0 else float("nan")
        rng_str = f"[{pb.min():.4f}, {pb.max():.4f}]"
        print(
            f"    D{idx_b:02d}   {len(b_idx):7,d}  {rng_str:^19s}  "
            f"{mean_p:9.4%}  {real_r:9.4%}  {real_r - mean_p:+10.4%}  {lift:6.3f}x"
        )
    print(f"    Top10%(D10) - Bot10%(D01) 真实胜率差: {decile_rates[-1] - decile_rates[0]:+.4%}")
    print("=" * 78)


# =========================================================
# 主流程
# =========================================================
def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请在 GPU 环境下运行。")

    model_path = args.artifact_dir / "model.ubj"
    meta_path = args.artifact_dir / "meta.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"未找到训练产物 ({model_path})，请先运行 train_binary.py")
    if not args.infer.exists():
        raise FileNotFoundError(f"未找到推理集: {args.infer}")

    # 1) 读取并校验二分类元数据
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("objective") != "binary:logistic":
        raise ValueError(
            f"模型类型不匹配: meta.json 中 objective={meta.get('objective')}，"
            f"请确认 --artifact-dir 指向的是 train_binary.py 生成的产物。"
        )

    id_cols = meta["id_cols"]
    feat_cols = meta["feature_cols"]
    label_col = meta.get("label_col", "label")
    best_iter = int(meta["best_iteration"])
    temperature = float(meta["temperature"])
    train_pos_rate = meta.get("train_pos_rate", None)

    # 2) 加载模型并绑定 CUDA
    booster = xgb.Booster()
    booster.load_model(model_path)
    booster.set_param({"device": "cuda"})
    pos_str = f" | TrainPosRate={train_pos_rate:.4%}" if train_pos_rate is not None else ""
    print(f"[Init] 二分类模型加载成功 | BestIter={best_iter} | T={temperature:.4f}{pos_str}")

    # 3) 一次性读取 Parquet（若包含 label 列则一并读出供后续自动评估）
    t0 = time.perf_counter()
    pf = pq.ParquetFile(args.infer)
    avail_cols = set(pf.schema_arrow.names)
    missing = [c for c in (id_cols + feat_cols) if c not in avail_cols]
    if missing:
        raise ValueError(f"推理集缺少必需列: {missing[:10]} (共 {len(missing)} 列)")

    has_label_col = (label_col in avail_cols) and (label_col not in id_cols) and (label_col not in feat_cols)
    read_cols = id_cols + feat_cols + ([label_col] if has_label_col else [])
    table = pq.read_table(args.infer, columns=read_cols)
    n_rows = table.num_rows
    if n_rows == 0:
        raise ValueError(f"推理集 {args.infer} 行数为 0")

    # 保留原始 ID 列（零拷贝留在内存，等待最后对齐写出）
    id_arrays = [table[c] for c in id_cols]
    id_fields = [table.schema.field(c) for c in id_cols]

    # 若存在标签列，提取非空掩码和标签值用于评估（不影响推理写出）
    y_valid_mask = None
    y_valid_np = None
    if has_label_col:
        y_col = table[label_col]
        valid_mask = pc.is_valid(y_col).to_numpy(zero_copy_only=False).astype(bool)
        if valid_mask.any():
            y_tmp = y_col.to_numpy(zero_copy_only=False)[valid_mask].astype(np.int32)
            if int(y_tmp.min()) >= 0 and int(y_tmp.max()) <= 1:
                y_valid_mask = valid_mask
                y_valid_np = y_tmp
            else:
                print(f"[Eval] 检测到 {label_col} 列值超出 0/1 范围，跳过二分类评估。")

    # 提取特征并一次性推入 GPU 显存
    X_cpu = np.empty((n_rows, len(feat_cols)), dtype=np.float32)
    for j, col in enumerate(feat_cols):
        X_cpu[:, j] = table[col].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    del table
    gc.collect()

    X_gpu = torch.from_numpy(X_cpu).to(device="cuda", dtype=torch.float32)
    del X_cpu

    dinfer = xgb.DMatrix(X_gpu, feature_names=feat_cols)
    del X_gpu
    torch.cuda.empty_cache()
    t_load = time.perf_counter() - t0
    print(f"[GPU Load] 推理集 ({n_rows:,}, {len(feat_cols)}) 已一次性加载至 GPU ({t_load:.2f}s)")

    # 4) 纯 GPU 一次性推理 + GPU 温度缩放 Sigmoid
    t1 = time.perf_counter()
    raw_logits = booster.predict(
        dinfer,
        iteration_range=(0, best_iter + 1),
        output_margin=True,
    ).reshape(-1)
    del dinfer

    if raw_logits.shape[0] != n_rows:
        raise RuntimeError(f"推理输出行数 ({raw_logits.shape[0]}) 与输入行数 ({n_rows}) 不一致")

    logits_gpu = torch.from_numpy(raw_logits).to("cuda", dtype=torch.float32)
    p1 = torch.sigmoid(logits_gpu / temperature).cpu().numpy().astype(np.float32)
    del logits_gpu, raw_logits
    torch.cuda.empty_cache()
    t_infer = time.perf_counter() - t1

    print(
        f"[Infer] GPU 推理完成 | {n_rows:,} 行耗时 {t_infer:.2f}s "
        f"({n_rows / max(t_infer, 1e-6):,.0f} rows/s)"
    )

    # 5) 严格按原行顺序拼接 id0..id(m) + p1（或 p0, p1）写出 CSV（默认，Excel 可直接打开）
    t2 = time.perf_counter()
    if args.with_p0:
        p0 = (1.0 - p1).astype(np.float32)
        prob_fields = [
            pa.field("p0", pa.float32(), nullable=False),
            pa.field("p1", pa.float32(), nullable=False),
        ]
        prob_arrays = [
            pa.array(p0, type=pa.float32()),
            pa.array(p1, type=pa.float32()),
        ]
    else:
        prob_fields = [pa.field("p1", pa.float32(), nullable=False)]
        prob_arrays = [pa.array(p1, type=pa.float32())]

    out_schema = pa.schema(id_fields + prob_fields)
    out_table = pa.Table.from_arrays(id_arrays + prob_arrays, schema=out_schema)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".parquet":
        pq.write_table(out_table, args.output, compression="zstd")
    else:
        pcsv.write_csv(out_table, str(args.output))
    print(f"[Save] 结果已写出至 {args.output.resolve()} ({time.perf_counter() - t2:.2f}s)")

    # 6) 预测概率分布统计 + 前 3 行抽检
    q10, q50, q90 = np.percentile(p1, [10, 50, 90])
    nan_cnt = int(np.isnan(p1).sum())
    print(
        f"\n[Stats] p1 分布 | mean={p1.mean():.5f} | std={p1.std():.5f} | "
        f"min={p1.min():.5f} | p10={q10:.5f} | p50={q50:.5f} | p90={q90:.5f} | "
        f"max={p1.max():.5f} | NaN={nan_cnt}"
    )

    cols_desc = "p0, p1" if args.with_p0 else "p1"
    print(f"[Check] 输出前 3 行抽检 (输出概率列: {cols_desc}):")
    for i in range(min(3, n_rows)):
        ids_str = ", ".join(f"{c}={out_table[c][i].as_py()}" for c in id_cols)
        p1_val = float(p1[i])
        print(f"  Row {i} | {ids_str} | p1={p1_val:.6f} (p0={1.0 - p1_val:.6f})")

    # 7) 若推理集包含有效标签，自动输出完整二分类评估报告
    if y_valid_np is not None:
        group_vals = None
        group_name = args.group_col.strip()
        if group_name and group_name in id_cols:
            g_arr = id_arrays[id_cols.index(group_name)].to_numpy(zero_copy_only=False)
            group_vals = g_arr[y_valid_mask]
        print_evaluation_report(
            p1=p1[y_valid_mask],
            y_true=y_valid_np,
            main_thr=args.threshold,
            train_pos_rate=train_pos_rate,
            group_values=group_vals,
            group_col_name=group_name if group_vals is not None else None,
        )
    else:
        print("\n[Eval] 推理集无有效标签，跳过分类评估。")


if __name__ == "__main__":
    main()
