# infer.py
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
    parser = argparse.ArgumentParser(description="XGBoost GPU 一次性全量推理（ID对齐全概率输出）")
    parser.add_argument("--infer", type=Path, default=Path("./data/infer.parquet"))
    parser.add_argument("--output", type=Path, default=Path("./data/predictions.parquet"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("./artifacts"))
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请在 GPU 环境下运行。")

    model_path = args.artifact_dir / "model.ubj"
    meta_path = args.artifact_dir / "meta.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"未找到训练产物 ({model_path})，请先运行 train.py")
    if not args.infer.exists():
        raise FileNotFoundError(f"未找到推理集: {args.infer}")

    # 1) 读取元数据（自动适配 32 / 64 等任意分类数与特征顺序）
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    id_cols = meta["id_cols"]
    feat_cols = meta["feature_cols"]
    num_classes = int(meta["num_classes"])
    best_iter = int(meta["best_iteration"])
    temperature = float(meta["temperature"])

    # 2) 加载模型并绑定 CUDA
    booster = xgb.Booster()
    booster.load_model(model_path)
    booster.set_param({"device": "cuda"})
    print(
        f"[Init] 模型加载成功 | Classes={num_classes} | "
        f"BestIter={best_iter} | T={temperature:.4f}"
    )

    # 3) 一次性读取 Parquet（只读 ID 列与特征列，自动忽略 label 是否存在）
    t0 = time.perf_counter()
    pf = pq.ParquetFile(args.infer)
    avail_cols = set(pf.schema_arrow.names)
    missing = [c for c in (id_cols + feat_cols) if c not in avail_cols]
    if missing:
        raise ValueError(f"推理集缺少必需列: {missing[:10]} (共 {len(missing)} 列)")

    table = pq.read_table(args.infer, columns=id_cols + feat_cols)
    n_rows = table.num_rows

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

    # 4) 纯 GPU 一次性推理 + GPU 温度缩放 Softmax
    t1 = time.perf_counter()
    raw_logits = booster.predict(
        dinfer,
        iteration_range=(0, best_iter + 1),
        output_margin=True,
    ).reshape(n_rows, num_classes)
    del dinfer

    logits_gpu = torch.from_numpy(raw_logits).to("cuda", dtype=torch.float32)
    probs = torch.softmax(logits_gpu / temperature, dim=1).cpu().numpy().astype(np.float32)
    del logits_gpu, raw_logits
    torch.cuda.empty_cache()
    t_infer = time.perf_counter() - t1

    print(
        f"[Infer] GPU 推理完成 | {n_rows:,} 行耗时 {t_infer:.2f}s "
        f"({n_rows / max(t_infer, 1e-6):,.0f} rows/s)"
    )

    # 5) 严格按原行顺序拼接 id0..id(m) + p0..p(K-1) 写出 Parquet
    t2 = time.perf_counter()
    prob_cols = [f"p{k}" for k in range(num_classes)]
    out_schema = pa.schema(id_fields + [pa.field(c, pa.float32(), nullable=False) for c in prob_cols])
    out_arrays = id_arrays + [pa.array(probs[:, k], type=pa.float32()) for k in range(num_classes)]
    out_table = pa.Table.from_arrays(out_arrays, schema=out_schema)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_table, args.output, compression="zstd")
    print(f"[Save] 结果已写出至 {args.output.resolve()} ({time.perf_counter() - t2:.2f}s)")

    # 6) 抽检前 3 行对齐与概率和校验
    print(f"\n[Check] 输出前 3 行抽检 (共 {num_classes} 维概率 p0..p{num_classes - 1}):")
    for i in range(min(3, n_rows)):
        ids_str = ", ".join(f"{c}={out_table[c][i].as_py()}" for c in id_cols)
        p_vec = probs[i]
        top3_idx = np.argsort(p_vec)[-3:][::-1]
        top3_str = ", ".join(f"bin{k}:{p_vec[k]:.4f}" for k in top3_idx)
        print(f"  Row {i} | {ids_str} | sum(p)={p_vec.sum():.6f} | Top3=[{top3_str}]")


if __name__ == "__main__":
    main()
