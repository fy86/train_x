# train.py
# top10 importance percent

import argparse
import gc
import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import xgboost as xgb
from scipy.optimize import minimize_scalar

# =========================================================
# 0. 命令行参数与默认配置（支持直接 python train.py 运行）
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(description="XGBoost GPU Vector-Leaf 全概率多分类训练")
    parser.add_argument("--num-classes", type=int, default=32, help="分类数，例如 32 或 64")
    parser.add_argument("--max-bin", type=int, default=64, help="特征分箱数（每列64离散值设为64）")

    # 数据路径
    parser.add_argument("--train", type=Path, default=Path("./data/train.parquet"))
    parser.add_argument("--val", type=Path, default=Path("./data/val.parquet"))
    parser.add_argument("--infer", type=Path, default=Path("./data/infer.parquet"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("./artifacts"))

    # 伪数据 vs 真实数据
    parser.add_argument("--real-data", action="store_true", help="使用真实 Parquet，不自动生成伪数据")
    parser.add_argument("--mock-train-rows", type=int, default=30_000)
    parser.add_argument("--mock-val-rows", type=int, default=10_000)
    parser.add_argument("--mock-infer-rows", type=int, default=10_000)
    parser.add_argument("--mock-features", type=int, default=500)

    # 核心超参（真实百万行数据时建议 --min-leaf-samples 1000 --lr 0.02 --rounds 4000）
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-leaf-samples", type=float, default=150.0,
                        help="期望每个叶子保底样本数（脚本自动按类别数折算成 min_child_weight）")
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
# 1. 伪数据生成（严格匹配通用 Parquet 格式，支持 32/64 动态切换）
# =========================================================
def _make_mock_table(
    n_rows: int,
    n_id_cols: int,
    n_features: int,
    feat_bins: int,
    num_classes: int,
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

    # 特征列 f0..f(n) (float32，64个离散值 + 1% NaN)
    X = rng.integers(0, feat_bins, size=(n_rows, n_features)).astype(np.float32)
    X[rng.random((n_rows, n_features)) < 0.01] = np.nan
    for j in range(n_features):
        arrays.append(pa.array(X[:, j], type=pa.float32(), from_pandas=True))
        names.append(f"f{j}")

    # 标签列 label (int32，按 num_classes 自动缩放分布)
    if with_label:
        center_f = (feat_bins - 1) / 2.0
        center_y = (num_classes - 1) / 2.0
        scale_ratio = num_classes / 64.0
        X_filled = np.nan_to_num(X[:, :6], nan=center_f)

        vol = (3.0 + 0.12 * X_filled[:, 0] + 0.06 * X_filled[:, 1]) * scale_ratio
        mu = center_y + scale_ratio * (
            0.25 * (X_filled[:, 2] - center_f)
            - 0.20 * (X_filled[:, 3] - center_f)
            + 0.15 * (X_filled[:, 4] - center_f)
            + 0.10 * np.sign(X_filled[:, 5] - center_f) * np.sqrt(np.abs(X_filled[:, 5] - center_f))
        )
        labels = np.clip(np.round(rng.normal(loc=mu, scale=vol)), 0, num_classes - 1).astype(np.int32)
        arrays.append(pa.array(labels, type=pa.int32()))
    else:
        arrays.append(pa.nulls(n_rows, type=pa.int32()))
    names.append("label")

    return pa.Table.from_arrays(arrays, names=names)


def ensure_mock_datasets(args):
    mock_sig = {
        "num_classes": args.num_classes,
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
                print(f"[Data] 检测到匹配的 {args.num_classes} 分类伪数据已存在，跳过生成。")
                return
        except Exception:
            pass

    print(f"[Data] 正在生成 {args.num_classes} 分类伪数据 Parquet ...")
    t0 = time.perf_counter()
    args.train.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    pq.write_table(
        _make_mock_table(args.mock_train_rows, 3, args.mock_features, args.max_bin,
                         args.num_classes, rng, True, 20250101),
        args.train, compression="zstd"
    )
    pq.write_table(
        _make_mock_table(args.mock_val_rows, 3, args.mock_features, args.max_bin,
                         args.num_classes, rng, True, 20260101),
        args.val, compression="zstd"
    )
    pq.write_table(
        _make_mock_table(args.mock_infer_rows, 3, args.mock_features, args.max_bin,
                         args.num_classes, rng, False, 20260601),
        args.infer, compression="zstd"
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
    num_classes: int,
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
    X_cpu = np.empty((n_rows, len(feat_cols)), dtype=np.float32)
    for j, col in enumerate(feat_cols):
        X_cpu[:, j] = table[col].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

    y_cpu = table[label_col].to_numpy(zero_copy_only=False).astype(np.int32, copy=True) # warning fix   : False -> True
    del table

    # 校验标签合法范围 [0, num_classes - 1]
    y_min, y_max = int(y_cpu.min()), int(y_cpu.max())
    if y_min < 0 or y_max >= num_classes:
        raise ValueError(f"{parquet_path.name} 标签范围 [{y_min}, {y_max}] 超出 [0, {num_classes - 1}]")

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
        f"[GPU Load] {parquet_path.name}: ({n_rows:,}, {len(feat_cols)}) "
        f"已一次性直载 GPU QuantileDMatrix ({time.perf_counter() - t0:.2f}s)"
    )
    return (qdm, y_cpu) if keep_cpu_label else (qdm, None)


# =========================================================
# 3. 评估工具（训练完成后一次性计算 RPS 与 GPU 温度校准）
# =========================================================
def compute_rps(probs: np.ndarray, y_true: np.ndarray) -> float:
    num_classes = probs.shape[1]
    cdf_pred = np.cumsum(probs, axis=1)
    k_idx = np.arange(num_classes, dtype=np.int32)[None, :]
    cdf_true = (k_idx >= y_true[:, None]).astype(np.float32)
    return float(np.mean(np.sum((cdf_pred[:, :-1] - cdf_true[:, :-1]) ** 2, axis=1) / (num_classes - 1)))


def gpu_softmax(logits_gpu: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.softmax(logits_gpu / temperature, dim=1)


# =========================================================
# 4. 主流程
# =========================================================
def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请在 GPU 环境下运行。")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Env] GPU: {gpu_name} | XGBoost: {xgb.__version__} | Classes: {args.num_classes} | MaxBin: {args.max_bin}")

    if not args.real_data:
        ensure_mock_datasets(args)

    # 1) 解析 Schema
    id_cols, feat_cols, label_col = parse_schema(args.train)
    print(f"[Schema] IDs({len(id_cols)}): {id_cols} | Features({len(feat_cols)}): {feat_cols[0]}..{feat_cols[-1]} | Label: {label_col}")

    # 2) 依次一次性加载到 GPU 显存并立即释放 CPU/原始 GPU 缓冲
    dtrain, _ = load_parquet_to_gpu_qdm(
        args.train, feat_cols, label_col, args.max_bin, args.num_classes,
        ref_dmat=None, keep_cpu_label=False
    )
    dval, y_val = load_parquet_to_gpu_qdm(
        args.val, feat_cols, label_col, args.max_bin, args.num_classes,
        ref_dmat=dtrain, keep_cpu_label=True
    )

    # 3) 自动按类别数换算 min_child_weight（保证 32/64 分类物理叶子样本约束一致）
    avg_hess = 2.0 * (1.0 / args.num_classes) * (1.0 - 1.0 / args.num_classes)
    min_child_weight = round(args.min_leaf_samples * avg_hess, 3)

    params = {
        "objective": "multi:softprob",
        "num_class": args.num_classes,
        "tree_method": "hist",
        "device": "cuda",
        "multi_strategy": "multi_output_tree",

        "max_bin": args.max_bin,
        "max_depth": args.max_depth,
        "min_child_weight": min_child_weight,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "colsample_bylevel": args.colsample_bylevel,
        "reg_lambda": args.reg_lambda,
        "reg_alpha": args.reg_alpha,
        "learning_rate": args.lr,
        "eval_metric": "mlogloss",
        "seed": args.seed,
    }
    print(
        f"[Params] max_depth={args.max_depth}, colsample_bytree={args.colsample_bytree}, "
        f"min_leaf_samples={args.min_leaf_samples} -> min_child_weight={min_child_weight}, "
        f"reg_lambda={args.reg_lambda}, lr={args.lr}"
    )

    # 4) 纯 GPU 闭环训练（无任何 CPU 回调，仅评估 val，GPU 利用率拉满）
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
        f"Best iter: {model.best_iteration} | Best val mlogloss: {model.best_score:.5f}"
    )

    # 5) GPU 温度缩放校准 + 一次性计算验证集最终 RPS
    val_logits_np = model.predict(
        dval,
        iteration_range=(0, model.best_iteration + 1),
        output_margin=True,
    ).reshape(-1, args.num_classes)

    logits_gpu = torch.from_numpy(val_logits_np).to("cuda", dtype=torch.float32)
    y_val_gpu = torch.from_numpy(y_val).to("cuda", dtype=torch.long)
    row_idx_gpu = torch.arange(len(y_val), device="cuda")

    def nll_on_gpu(temp: float) -> float:
        probs_g = gpu_softmax(logits_gpu, temp)
        p_true = torch.clamp(probs_g[row_idx_gpu, y_val_gpu], min=1e-12)
        return float(-torch.mean(torch.log(p_true)).item())

    nll_before = nll_on_gpu(1.0)
    res = minimize_scalar(nll_on_gpu, bounds=(0.2, 5.0), method="bounded")
    best_temp = float(res.x)
    nll_after = nll_on_gpu(best_temp)

    val_probs_calib = gpu_softmax(logits_gpu, best_temp).cpu().numpy()
    val_rps = compute_rps(val_probs_calib, y_val)
    del logits_gpu, y_val_gpu, row_idx_gpu
    torch.cuda.empty_cache()

    print(
        f"[Calib] 温度校准 T = {best_temp:.4f} | "
        f"Val NLL: {nll_before:.5f} -> {nll_after:.5f} | Val RPS: {val_rps:.6f}"
    )

    # 6) 输出 Top-10 特征重要度 (total_gain)
    """
    gain_scores = model.get_score(importance_type="total_gain")
    top10 = sorted(gain_scores.items(), key=lambda x: x[1], reverse=True)[:20] # top 20  10-> 20
    print("[Importance] Top-20 特征 (total_gain):")  #######################################################
    for feat, score in top10:
        print(f"    {feat:>6s}: {score:.2f}")
    """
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
        "xgboost_version": xgb.__version__,
        "id_cols": id_cols,
        "feature_cols": feat_cols,
        "label_col": label_col,
        "num_classes": args.num_classes,
        "max_bin": args.max_bin,
        "best_iteration": int(model.best_iteration),
        "best_val_mlogloss": float(model.best_score),
        "val_rps_calibrated": val_rps,
        "temperature": best_temp,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Save] 产物已保存: {model_path} & {meta_path}")


if __name__ == "__main__":
    main()
