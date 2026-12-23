# train_binary.py
# XGBoost GPU 原生二分类训练脚本 (binary:logistic + GPU温度校准 + AUC/PR-AUC/Brier)

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata


# =========================================================
# 0. 命令行参数与默认配置（支持直接 python train_binary.py 运行）
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(description="XGBoost GPU 原生二分类训练 (binary:logistic)")
    parser.add_argument("--max-bin", type=int, default=64, help="特征分箱数（每列64离散值设为64）")

    # 数据与产物路径（默认与多分类目录隔离，避免误覆盖）
    parser.add_argument("--train", type=Path, default=Path("./data_binary/train.parquet"))
    parser.add_argument("--val", type=Path, default=Path("./data_binary/val.parquet"))
    parser.add_argument("--infer", type=Path, default=Path("./data_binary/infer.parquet"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("./artifacts_binary"))

    # 伪数据 vs 真实数据
    parser.add_argument("--real-data", action="store_true", help="使用真实 Parquet，不自动生成伪数据")
    parser.add_argument("--mock-train-rows", type=int, default=30_000)
    parser.add_argument("--mock-val-rows", type=int, default=10_000)
    parser.add_argument("--mock-infer-rows", type=int, default=10_000)
    parser.add_argument("--mock-features", type=int, default=500)

    # 核心超参（真实百万行数据时建议 --min-leaf-samples 1000 --lr 0.02 --rounds 4000）
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument(
        "--min-leaf-samples",
        type=float,
        default=150.0,
        help="期望每个叶子保底样本数（脚本自动按训练集真实正样本率折算成 min_child_weight）",
    )
    parser.add_argument(
        "--scale-pos-weight",
        type=float,
        default=1.0,
        help="正样本权重（追求精准校准概率时建议保持 1.0）",
    )
    parser.add_argument("--colsample-bytree", type=float, default=0.20)
    parser.add_argument("--colsample-bylevel", type=float, default=0.60)
    parser.add_argument("--subsample", type=float, default=0.75)
    parser.add_argument("--reg-lambda", type=float, default=15.0)
    parser.add_argument("--reg-alpha", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--early-stop", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# =========================================================
# 1. 二分类伪数据生成（严格匹配通用 Parquet 格式）
# =========================================================
def _make_mock_table(
    n_rows: int,
    n_id_cols: int,
    n_features: int,
    feat_bins: int,
    rng: np.random.Generator,
    with_label: bool = True,
    date_start: int = 20260101,
) -> pa.Table:
    arrays, names = [], []

    # ID 列 (int32)
    stock_ids = rng.integers(0, 500, size=n_rows, dtype=np.int32)
    dates = (date_start + np.arange(n_rows, dtype=np.int32) // 500).astype(np.int32)
    bars = rng.integers(0, 16, size=n_rows, dtype=np.int32)
    base_ids = [stock_ids, dates, bars]
    for i in range(n_id_cols):
        arr = base_ids[i] if i < len(base_ids) else rng.integers(0, 100, size=n_rows, dtype=np.int32)
        arrays.append(pa.array(arr, type=pa.int32()))
        names.append(f"id{i}")

    # 特征列 f0..f(n-1) (float32，64个离散值 + 1% NaN)
    X = rng.integers(0, feat_bins, size=(n_rows, n_features)).astype(np.float32)
    X[rng.random((n_rows, n_features)) < 0.01] = np.nan
    for j in range(n_features):
        arrays.append(pa.array(X[:, j], type=pa.float32(), from_pandas=True))
        names.append(f"f{j}")

    # 标签列 label (int32，取值 0 / 1，由前 6 个特征通过 Logistic 模型生成)
    if with_label:
        center_f = (feat_bins - 1) / 2.0
        X_filled = np.nan_to_num(X[:, :6], nan=center_f)
        logit = (
            0.05 * (X_filled[:, 2] - center_f)
            - 0.04 * (X_filled[:, 3] - center_f)
            + 0.03 * (X_filled[:, 4] - center_f)
            + 0.12 * np.sign(X_filled[:, 5] - center_f) * np.sqrt(np.abs(X_filled[:, 5] - center_f))
            + 0.02 * (X_filled[:, 0] - center_f) * (X_filled[:, 1] - center_f) / max(center_f, 1.0)
        )
        prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
        labels = (rng.random(n_rows) < prob).astype(np.int32)
        arrays.append(pa.array(labels, type=pa.int32()))
    else:
        arrays.append(pa.nulls(n_rows, type=pa.int32()))
    names.append("label")

    return pa.Table.from_arrays(arrays, names=names)


def ensure_mock_datasets(args):
    mock_sig = {
        "task": "binary",
        "max_bin": args.max_bin,
        "n_train": args.mock_train_rows,
        "n_val": args.mock_val_rows,
        "n_infer": args.mock_infer_rows,
        "n_features": args.mock_features,
        "seed": args.seed,
    }
    sig_file = args.train.parent / ".mock_meta.json"
    all_exist = args.train.exists() and args.val.exists() and args.infer.exists()

    if all_exist and sig_file.exists():
        try:
            if json.loads(sig_file.read_text(encoding="utf-8")) == mock_sig:
                print("[Data] 检测到匹配的二分类伪数据已存在，跳过生成。")
                return
        except Exception:
            pass

    print("[Data] 正在生成二分类伪数据 Parquet ...")
    t0 = time.perf_counter()
    args.train.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    pq.write_table(
        _make_mock_table(args.mock_train_rows, 3, args.mock_features, args.max_bin, rng, True, 20250101),
        args.train,
        compression="zstd",
    )
    pq.write_table(
        _make_mock_table(args.mock_val_rows, 3, args.mock_features, args.max_bin, rng, True, 20260101),
        args.val,
        compression="zstd",
    )
    pq.write_table(
        _make_mock_table(args.mock_infer_rows, 3, args.mock_features, args.max_bin, rng, False, 20260601),
        args.infer,
        compression="zstd",
    )
    sig_file.write_text(json.dumps(mock_sig, indent=2), encoding="utf-8")
    print(f"[Data] 伪数据生成完成 ({time.perf_counter() - t0:.2f}s)")


# =========================================================
# 2. 通用 Schema 解析 & 一次性直载 GPU 构建 QuantileDMatrix
# =========================================================
def parse_schema(parquet_path: Path) -> Tuple[List[str], List[str], str]:
    cols = pq.read_schema(parquet_path).names
    id_cols = sorted([c for c in cols if c.startswith("id") and c[2:].isdigit()], key=lambda c: int(c[2:]))
    feat_cols = sorted([c for c in cols if c.startswith("f") and c[1:].isdigit()], key=lambda c: int(c[1:]))
    label_col = cols[-1]
    if not id_cols or not feat_cols or label_col in id_cols or label_col in feat_cols:
        raise ValueError(f"Schema 不符合通用规范: ids={len(id_cols)}, feats={len(feat_cols)}, last={label_col}")
    return id_cols, feat_cols, label_col


def load_parquet_to_gpu_qdm(
    parquet_path: Path,
    feat_cols: List[str],
    label_col: str,
    max_bin: int,
    ref_dmat: xgb.QuantileDMatrix = None,
    keep_cpu_label: bool = False,
):
    """一次性读入 Parquet -> 直推 GPU VRAM -> 在 GPU 上原位构建 QuantileDMatrix"""
    t0 = time.perf_counter()
    table = pq.read_table(parquet_path, columns=feat_cols + [label_col])

    # 过滤掉标签为 null 的行
    n_raw = table.num_rows
    table = table.filter(pc.is_valid(table[label_col]))
    if table.num_rows < n_raw:
        print(f"[Load] {parquet_path.name}: 过滤掉 {n_raw - table.num_rows} 条 null 标签行")

    n_rows = table.num_rows
    if n_rows == 0:
        raise ValueError(f"{parquet_path.name} 有效样本数为 0")

    X_cpu = np.empty((n_rows, len(feat_cols)), dtype=np.float32)
    for j, col in enumerate(feat_cols):
        X_cpu[:, j] = table[col].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

    y_cpu = table[label_col].to_numpy(zero_copy_only=False).astype(np.int32, copy=True)
    del table

    # 严格校验二分类标签仅包含 {0, 1}
    y_min, y_max = int(y_cpu.min()), int(y_cpu.max())
    if y_min < 0 or y_max > 1:
        raise ValueError(f"{parquet_path.name} 标签范围 [{y_min}, {y_max}] 非法，二分类仅允许 0 / 1")

    pos_rate = float(np.mean(y_cpu))

    # 一次性推送到 GPU 显存，直接在 GPU 上完成分桶与 QuantileDMatrix 构建
    X_gpu = torch.from_numpy(X_cpu).to(device="cuda", dtype=torch.float32)
    y_gpu = torch.from_numpy(y_cpu).to(device="cuda", dtype=torch.float32)
    del X_cpu

    qdm = xgb.QuantileDMatrix(
        X_gpu,
        label=y_gpu,
        ref=ref_dmat,
        feature_names=feat_cols,
        max_bin=max_bin,
    )

    # 立刻释放原始 GPU 浮点张量，显存里只保留压缩后的 QuantileDMatrix
    del X_gpu, y_gpu
    torch.cuda.empty_cache()
    gc.collect()

    print(
        f"[GPU Load] {parquet_path.name}: ({n_rows:,}, {len(feat_cols)}) | "
        f"PosRate={pos_rate:.4%} | 已一次性直载 GPU QuantileDMatrix ({time.perf_counter() - t0:.2f}s)"
    )
    return (qdm, y_cpu, pos_rate) if keep_cpu_label else (qdm, None, pos_rate)


# =========================================================
# 3. 二分类评估工具（Brier Score / ROC-AUC / PR-AUC，零额外依赖）
# =========================================================
def compute_binary_metrics(probs: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int32)

    brier = float(np.mean((probs - y_true) ** 2))
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(len(y_true) - n_pos)

    if n_pos == 0 or n_neg == 0:
        return {"brier": brier, "roc_auc": float("nan"), "pr_auc": float("nan")}

    # 精确 ROC-AUC（Mann-Whitney U 统计量，平局取平均秩，等价于 sklearn roc_auc_score）
    ranks = rankdata(probs, method="average")
    roc_auc = float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    # 精确 PR-AUC（Average Precision，按唯一阈值聚合，等价于 sklearn average_precision_score）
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
    pr_auc = float(np.sum(recall_diffs * precisions))

    return {"brier": brier, "roc_auc": roc_auc, "pr_auc": pr_auc}


# =========================================================
# 4. 主流程
# =========================================================
def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请在 GPU 环境下运行。")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Env] GPU: {gpu_name} | XGBoost: {xgb.__version__} | Task: Binary | MaxBin: {args.max_bin}")

    if not args.real_data:
        ensure_mock_datasets(args)

    # 1) 解析 Schema
    id_cols, feat_cols, label_col = parse_schema(args.train)
    print(
        f"[Schema] IDs({len(id_cols)}): {id_cols} | "
        f"Features({len(feat_cols)}): {feat_cols[0]}..{feat_cols[-1]} | Label: {label_col}"
    )

    # 2) 依次一次性加载到 GPU 显存并立即释放 CPU/原始 GPU 缓冲
    dtrain, _, train_pos_rate = load_parquet_to_gpu_qdm(
        args.train, feat_cols, label_col, args.max_bin, ref_dmat=None, keep_cpu_label=False
    )
    dval, y_val, val_pos_rate = load_parquet_to_gpu_qdm(
        args.val, feat_cols, label_col, args.max_bin, ref_dmat=dtrain, keep_cpu_label=True
    )

    if train_pos_rate <= 0.0 or train_pos_rate >= 1.0:
        raise ValueError(f"训练集只包含单一类别 (pos_rate={train_pos_rate:.6f})，无法进行二分类训练。")

    # 3) 按训练集真实正样本率精确折算 min_child_weight
    #    binary:logistic 的单样本 Hessian = p*(1-p)（无多分类的系数 2）；
    #    考虑 scale_pos_weight=w 时，平均加权 Hessian = p*(1-p)*w / (p*w + 1 - p)
    w = args.scale_pos_weight
    avg_hess = (train_pos_rate * (1.0 - train_pos_rate) * w) / (train_pos_rate * w + (1.0 - train_pos_rate))
    min_child_weight = round(args.min_leaf_samples * avg_hess, 3)

    params = {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "device": "cuda",
        "max_bin": args.max_bin,
        "max_depth": args.max_depth,
        "min_child_weight": min_child_weight,
        "scale_pos_weight": args.scale_pos_weight,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "colsample_bylevel": args.colsample_bylevel,
        "reg_lambda": args.reg_lambda,
        "reg_alpha": args.reg_alpha,
        "learning_rate": args.lr,
        # 最后一个指标 logloss 作为 early_stopping 监控主指标，同时每 50 轮打印 auc
        "eval_metric": ["auc", "logloss"],
        "seed": args.seed,
    }
    print(
        f"[Params] max_depth={args.max_depth}, colsample_bytree={args.colsample_bytree}, "
        f"train_pos_rate={train_pos_rate:.4%}, scale_pos_weight={args.scale_pos_weight}, "
        f"min_leaf_samples={args.min_leaf_samples} -> min_child_weight={min_child_weight}, "
        f"reg_lambda={args.reg_lambda}, lr={args.lr}"
    )

    # 4) 纯 GPU 闭环训练
    print("[Train] 开始纯 GPU 闭环训练 ...")
    t0 = time.perf_counter()
    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=args.rounds,
        evals=[(dval, "val")],
        early_stopping_rounds=args.early_stop,
        verbose_eval=50,
    )
    train_sec = time.perf_counter() - t0
    total_iters = model.num_boosted_rounds()
    print(
        f"[Train] 训练完成 ({train_sec:.2f}s, {total_iters / max(train_sec, 1e-6):.1f} iters/s) | "
        f"Best iter: {model.best_iteration} | Best val logloss: {model.best_score:.5f}"
    )

    # 5) GPU 温度缩放校准 + 验证集综合指标评估
    #    注意：binary:logistic 的 output_margin 返回 1 维 logit (N,)
    val_logits_np = model.predict(
        dval,
        iteration_range=(0, model.best_iteration + 1),
        output_margin=True,
    ).reshape(-1)

    logits_gpu = torch.from_numpy(val_logits_np).to("cuda", dtype=torch.float32)
    y_val_gpu = torch.from_numpy(y_val).to("cuda", dtype=torch.float32)

    def nll_on_gpu(temp: float) -> float:
        return float(F.binary_cross_entropy_with_logits(logits_gpu / temp, y_val_gpu).item())

    nll_before = nll_on_gpu(1.0)
    res = minimize_scalar(nll_on_gpu, bounds=(0.2, 5.0), method="bounded")
    best_temp = float(res.x)
    nll_after = nll_on_gpu(best_temp)

    val_probs_raw = torch.sigmoid(logits_gpu).cpu().numpy()
    val_probs_calib = torch.sigmoid(logits_gpu / best_temp).cpu().numpy()
    del logits_gpu, y_val_gpu
    torch.cuda.empty_cache()

    metrics_raw = compute_binary_metrics(val_probs_raw, y_val)
    metrics_calib = compute_binary_metrics(val_probs_calib, y_val)

    print(
        f"[Calib] 温度校准 T = {best_temp:.4f} | "
        f"Val LogLoss: {nll_before:.5f} -> {nll_after:.5f} | "
        f"Val Brier: {metrics_raw['brier']:.6f} -> {metrics_calib['brier']:.6f} | "
        f"Val ROC-AUC: {metrics_calib['roc_auc']:.5f} | "
        f"Val PR-AUC: {metrics_calib['pr_auc']:.5f}"
    )

    # 6) 输出 Top-20 特征重要度 (total_gain + 占比百分比)
    gain_scores = model.get_score(importance_type="total_gain")
    total_gain_sum = sum(gain_scores.values())
    top20 = sorted(gain_scores.items(), key=lambda x: x[1], reverse=True)[:20]

    print(f"[Importance] Top-20 特征 (total_gain, total={total_gain_sum:.2f}):")
    cum_pct = 0.0
    for rank, (feat, score) in enumerate(top20, start=1):
        pct = (score / total_gain_sum * 100.0) if total_gain_sum > 0 else 0.0
        cum_pct += pct
        print(f"    {rank:2d}. {feat:>6s}: {score:10.2f} ({pct:6.2f}% | 累计 {cum_pct:6.2f}%)")

    # 7) 保存产物与元数据
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.artifact_dir / "model.ubj"
    meta_path = args.artifact_dir / "meta.json"
    model.save_model(model_path)

    meta = {
        "task": "binary",
        "objective": "binary:logistic",
        "xgboost_version": xgb.__version__,
        "id_cols": id_cols,
        "feature_cols": feat_cols,
        "label_col": label_col,
        "max_bin": args.max_bin,
        "train_pos_rate": train_pos_rate,
        "val_pos_rate": val_pos_rate,
        "scale_pos_weight": args.scale_pos_weight,
        "best_iteration": int(model.best_iteration),
        "best_val_logloss": float(model.best_score),
        "val_logloss_calibrated": nll_after,
        "val_brier_calibrated": metrics_calib["brier"],
        "val_roc_auc": metrics_calib["roc_auc"],
        "val_pr_auc": metrics_calib["pr_auc"],
        "temperature": best_temp,
        "calibration_formula": "sigmoid(raw_margin / temperature)",
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Save] 产物已保存: {model_path} & {meta_path}")


if __name__ == "__main__":
    main()
