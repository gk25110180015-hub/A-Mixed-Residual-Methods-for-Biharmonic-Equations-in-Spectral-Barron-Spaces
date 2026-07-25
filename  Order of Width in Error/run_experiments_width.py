#!/usr/bin/env python3

from __future__ import annotations

import csv
import gc
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_PY = SCRIPT_DIR / "main.py"
RESULTS_CSV = SCRIPT_DIR / "hyperparam_results.csv"
FAILURES_CSV = SCRIPT_DIR / "hyperparam_failures.csv"

RANDOM_SEEDS = list(range(40, 50))
HIDDEN_FEATURES_LIST = [25, 50, 100, 200, 400, 600, 800, 1000, 2500]

RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"


def _clear_cuda_memory_best_effort() -> None:
   
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _load_completed_pairs() -> Set[Tuple[int, int]]:
    
    done: Set[Tuple[int, int]] = set()
    if not RESULTS_CSV.is_file():
        return done
    try:
        with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return done
            for row in reader:
                if not row:
                    continue
                try:
                    rs = row.get("random_seed")
                    hf = row.get("HIDDEN_FEATURES")
                    if rs is None or hf is None or rs == "" or hf == "":
                        continue
                    done.add((int(rs), int(hf)))
                except (ValueError, TypeError):
                    continue
    except OSError as e:
        print(f"{RED}[警告]{RESET} 读取 {RESULTS_CSV} 失败，将从头跑全部组合: {e}")
    return done


def _append_result_row(row: Dict[str, object]) -> None:
    fieldnames = [
        "random_seed",
        "HIDDEN_FEATURES",
        "final_total_loss",
        "err_u",
        "err_grad_u",
        "err_lap_u",
        "err_grad_lap_u",
        "err_biharmonic",
        "combined_err",
        "H1_Error_Sq",
        "Lap_Phi0_Error_Sq",
        "Lap_Phi1_Error_Sq",
        "Phi1_Consistency_Sq",
    ]
    new_file = not RESULTS_CSV.is_file() or RESULTS_CSV.stat().st_size == 0
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})
        f.flush()
        os.fsync(f.fileno())


def _append_failure_row(
    random_seed: int, hidden_features: int, message: str, returncode: Optional[int]
) -> None:
    fieldnames = ["timestamp_utc", "random_seed", "HIDDEN_FEATURES", "returncode", "message"]
    new_file = not FAILURES_CSV.is_file() or FAILURES_CSV.stat().st_size == 0
    ts = datetime.now(timezone.utc).isoformat()
    with open(FAILURES_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            w.writeheader()
        w.writerow(
            {
                "timestamp_utc": ts,
                "random_seed": random_seed,
                "HIDDEN_FEATURES": hidden_features,
                "returncode": returncode if returncode is not None else "",
                "message": message.replace("\n", " ")[:8000],
            }
        )
        f.flush()
        os.fsync(f.fileno())


def _run_one(random_seed: int, hidden_features: int) -> None:
    tmp_json = SCRIPT_DIR / f"_tmp_results_seed{random_seed}_h{hidden_features}.json"
    if tmp_json.exists():
        try:
            tmp_json.unlink()
        except OSError:
            pass

    cmd = [
        sys.executable,
        str(MAIN_PY),
        "--random-seed",
        str(random_seed),
        "--hidden-features",
        str(hidden_features),
        "--results-json",
        str(tmp_json),
    ]

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(SCRIPT_DIR),
            check=False,
        )
        rc = proc.returncode
    except Exception as e:
        _clear_cuda_memory_best_effort()
        msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        print(
            f"{RED}{BOLD}[实验失败 — subprocess 异常]{RESET} "
            f"seed={random_seed}, HIDDEN_FEATURES={hidden_features}\n{msg}"
        )
        _append_failure_row(random_seed, hidden_features, msg, None)
        return

    if rc != 0:
        _clear_cuda_memory_best_effort()
        print(
            f"{RED}{BOLD}[实验失败 — 非零退出码]{RESET} seed={random_seed}, "
            f"HIDDEN_FEATURES={hidden_features}, returncode={rc}"
        )
        _append_failure_row(
            random_seed,
            hidden_features,
            f"subprocess exit code {rc} (常见原因: CUDA OOM、数值错误等)",
            rc,
        )
        try:
            if tmp_json.exists():
                tmp_json.unlink()
        except OSError:
            pass
        return

    if not tmp_json.is_file():
        _clear_cuda_memory_best_effort()
        msg = "训练进程退出码为 0 但未生成 results JSON 文件"
        print(f"{RED}{BOLD}[实验失败 — 无结果文件]{RESET} seed={random_seed}, HIDDEN_FEATURES={hidden_features}")
        _append_failure_row(random_seed, hidden_features, msg, rc)
        return

    data = None
    try:
        with open(tmp_json, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        _clear_cuda_memory_best_effort()
        msg = f"读取结果 JSON 失败: {e}"
        print(
            f"{RED}{BOLD}[实验失败 — JSON 解析]{RESET} "
            f"seed={random_seed}, HIDDEN_FEATURES={hidden_features}: {e}"
        )
        _append_failure_row(random_seed, hidden_features, msg, rc)
    finally:
        try:
            if tmp_json.exists():
                tmp_json.unlink()
        except OSError:
            pass

    if data is None:
        return

    row = {
        "random_seed": int(data.get("random_seed", random_seed)),
        "HIDDEN_FEATURES": int(data.get("HIDDEN_FEATURES", hidden_features)),
        "final_total_loss": data.get("final_total_loss", ""),
        "err_u": data.get("err_u", ""),
        "err_grad_u": data.get("err_grad_u", ""),
        "err_lap_u": data.get("err_lap_u", ""),
        "err_grad_lap_u": data.get("err_grad_lap_u", ""),
        "err_biharmonic": data.get("err_biharmonic", ""),
        "combined_err": data.get("combined_err", ""),
        "H1_Error_Sq": data.get("H1_Error_Sq", ""),
        "Lap_Phi0_Error_Sq": data.get("Lap_Phi0_Error_Sq", ""),
        "Lap_Phi1_Error_Sq": data.get("Lap_Phi1_Error_Sq", ""),
        "Phi1_Consistency_Sq": data.get("Phi1_Consistency_Sq", ""),
    }
    _append_result_row(row)
    print(
        f"[完成并写入 CSV] random_seed={random_seed}, HIDDEN_FEATURES={hidden_features}, "
        f"combined_err={row.get('combined_err')}"
    )


def main() -> None:
    if not MAIN_PY.is_file():
        print(f"{RED}未找到 main.py: {MAIN_PY}{RESET}")
        sys.exit(1)

    completed = _load_completed_pairs()
    total = len(RANDOM_SEEDS) * len(HIDDEN_FEATURES_LIST)
    print(f"计划组合数: {total}；已完成（将跳过）: {len(completed)}")

    for hidden_features in HIDDEN_FEATURES_LIST:
        for random_seed in RANDOM_SEEDS:
            key = (random_seed, hidden_features)
            if key in completed:
                print(
                    f"[跳过] 已在 {RESULTS_CSV.name} 中: "
                    f"random_seed={random_seed}, HIDDEN_FEATURES={hidden_features}"
                )
                continue

            print(
                f"\n>>> 开始: random_seed={random_seed}, HIDDEN_FEATURES={hidden_features} "
                f"({datetime.now().isoformat(timespec='seconds')})"
            )
            try:
                _run_one(random_seed, hidden_features)
            except Exception as e:
                _clear_cuda_memory_best_effort()
                msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
                print(
                    f"{RED}{BOLD}[实验失败 — 未预期异常]{RESET} seed={random_seed}, "
                    f"HIDDEN_FEATURES={hidden_features}\n{msg}"
                )
                _append_failure_row(random_seed, hidden_features, msg, None)

    print(f"\n全部调度结束。成功结果: {RESULTS_CSV}；失败记录: {FAILURES_CSV}")


if __name__ == "__main__":
    main()
