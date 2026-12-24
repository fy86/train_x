# infer_binary.py
# XGBoost GPU 原生二分类一次性全量推理（ID对齐 + GPU温度校准 Sigmoid）

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import xgboost as xgb


def parse_args():
    parser = argparse.ArgumentParser(description="XGBoost GPU 二分类一次性全量推理（ID对齐概率输出）")
    parser.add_argument("--infer", type=Path, default=Path("./data_binary/infer.parquet"))
    parser.add_argument("--output", type=Path, default=Path("./data_binary/predictions.parquet"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("./artifacts_binary"))
    parser.add_argument(
        "--with-p0",
        action="store_true",
        help="同时输出 p0 和 p1 两列（默认仅输出正类概率 p1；加上此参数可与多分类 p0..pK 格式保持一致）",
    )
    return parser.parse_args()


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
    best_iter = int(meta["best_iteration"])
    temperature = float(meta["temperature"])
    train_pos_rate = meta.get("train_pos_rate", None)

    # 2) 加载模型并绑定 CUDA
    booster = xgb.Booster()
    booster.load_model(model_path)
    booster.set_param({"device": "cuda"})
    pos_str = f" | TrainPosRate={train_pos_rate:.4%}" if train_pos_rate is not None else ""
    print(f"[Init] 二分类模型加载成功 | BestIter={best_iter} | T={temperature:.4f}{pos_str}")

    # 3) 一次性读取 Parquet（只读 ID 列与特征列，自动忽略 label 是否存在）
    t0 = time.perf_counter()
    pf = pq.ParquetFile(args.infer)
    avail_cols = set(pf.schema_arrow.names)
    missing = [c for c in (id_cols + feat_cols) if c not in avail_cols]
    if missing:
        raise ValueError(f"推理集缺少必需列: {missing[:10]} (共 {len(missing)} 列)")

    table = pq.read_table(args.infer, columns=id_cols + feat_cols)
    n_rows = table.num_rows
    if n_rows == 0:
        raise ValueError(f"推理集 {args.infer} 行数为 0")

    # 保留原始 ID 列（零拷贝留在内存，等待最后对齐写出）
    id_arrays = [table[c] for c in id_cols]
    id_fields = [table.schema.field(c) for c in id_cols]

    # 提取特征并一次性推入 GPU 显存
    X_cpu = np.empty((n_rows, len(feat_cols)), dtype=np.float32)
    for j, col in enumerate(feat_cols):
        X_cpu[:, j] = table[col].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    del table
    gc.collect()

    X_gpu = torch.from_numpy(X_cpu).to(device="cuda", dtype=torch.float32)
    del X_cpu

    # 零拷贝在 GPU 上构建 DMatrix 并立即释放原始 X_gpu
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

    # 5) 严格按原行顺序拼接 id0..id(m) + p1（或 p0, p1）写出 Parquet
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
    pq.write_table(out_table, args.output, compression="zstd")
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


if __name__ == "__main__":
    main()
