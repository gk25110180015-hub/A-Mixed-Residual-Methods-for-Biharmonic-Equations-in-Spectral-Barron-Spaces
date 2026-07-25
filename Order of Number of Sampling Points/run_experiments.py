

import csv
import gc
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path


RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


RANDOM_SEEDS = list(range(40, 50))          

POINT_PAIRS = [                              
    (4000,  6000),
    (6000,  6000),
    (8000,  6000),
    (11000, 6000),
    (15000, 6000),
    (20000, 6000),
    (26000, 6000),
    (32000, 6000),
]


SCRIPT_DIR  = Path(__file__).parent.resolve()
MAIN_SCRIPT = SCRIPT_DIR / "main.py"
CSV_FILE    = SCRIPT_DIR / "hyperparam_results.csv"
FAIL_LOG    = SCRIPT_DIR / "failed_runs.log"

CSV_FIELDNAMES = [
    "random_seed", "N_COLLOCATION", "N_BOUNDARY",
    "err_u", "err_grad_u", "err_lap_u", "err_grad_lap_u", "err_biharmonic",
    "combined_err", "H1_Error", "Lap_Phi0_Error", "Lap_Phi1_Error", "Phi1_Consistency",
    "elapsed_sec", "timestamp",
]



def init_csv() -> None:
    
    if not CSV_FILE.exists():
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()


def load_completed_runs() -> set:
    
    completed: set = set()
    if not CSV_FILE.exists():
        return completed
    with open(CSV_FILE, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                key = (
                    int(row["random_seed"]),
                    int(row["N_COLLOCATION"]),
                    int(row["N_BOUNDARY"]),
                )
                completed.add(key)
            except (KeyError, ValueError):
                pass
    return completed


def append_result(row_dict: dict) -> None:
    
    with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writerow(row_dict)


def log_failure(seed: int, n_coll: int, n_bnd: int, error_msg: str) -> None:
    
    with open(FAIL_LOG, "a", encoding="utf-8") as f:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{ts}] FAILED  seed={seed}  N_COLL={n_coll}  N_BND={n_bnd}\n")
        f.write(f"  {error_msg[:600]}\n\n")



def parse_errors(output: str) -> dict:
    
    patterns = {
        "err_u":            r"Relative L2 Error for u:\s*([\d.eE+\-]+)",
        "err_grad_u":       r"Relative L2 Error for [∇\\∇]u:\s*([\d.eE+\-]+)",
        "err_lap_u":        r"Relative L2 Error for [ΔΔ]u:\s*([\d.eE+\-]+)",
        "err_grad_lap_u":   r"Relative L2 Error for [∇\\∇]\([ΔΔ]u\):\s*([\d.eE+\-]+)",
        "err_biharmonic":   r"Relative L2 Error for [ΔΔ]\^2u:\s*([\d.eE+\-]+)",
        "combined_err":     r"Combined Metric\):\s*([\d.eE+\-]+)",
        "H1_Error":         r"H1 Error \(phi0 vs u\):\s*([\d.eE+\-]+)",
        "Lap_Phi0_Error":   r"Lap Error \(Delta phi0 vs Delta u\):\s*([\d.eE+\-]+)",
        "Lap_Phi1_Error":   r"Lap Error \(Delta phi1 vs Delta\^2 u\):\s*([\d.eE+\-]+)",
        "Phi1_Consistency": r"Consistency \(phi1 vs Delta u\):\s*([\d.eE+\-]+)",
    }
    result: dict = {}
    for key, pattern in patterns.items():
        m = re.search(pattern, output)
        result[key] = float(m.group(1)) if m else float("nan")
    return result



def run_experiment(seed: int, n_coll: int, n_bnd: int) -> tuple[bool, dict, str]:
    
    cmd = [
        sys.executable, str(MAIN_SCRIPT),
        "--seed",         str(seed),
        "--n_collocation", str(n_coll),
        "--n_boundary",   str(n_bnd),
    ]

    stdout_buf: list[str] = []
    stderr_buf: list[str] = []

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(SCRIPT_DIR),
        bufsize=1,
    )

    def _stream(pipe, buf: list, dest):
        for line in pipe:
            print(line, end="", file=dest, flush=True)
            buf.append(line)

    t_out = threading.Thread(target=_stream, args=(process.stdout, stdout_buf, sys.stdout), daemon=True)
    t_err = threading.Thread(target=_stream, args=(process.stderr, stderr_buf, sys.stderr), daemon=True)
    t_out.start()
    t_err.start()

    process.wait()
    t_out.join()
    t_err.join()

    stdout_text = "".join(stdout_buf)
    stderr_text = "".join(stderr_buf)

    if process.returncode != 0:
        combined_err_text = stderr_text + stdout_text
        return False, {}, combined_err_text

    metrics = parse_errors(stdout_text)
    return True, metrics, ""



def main() -> None:
    init_csv()
    completed = load_completed_runs()

    total   = len(RANDOM_SEEDS) * len(POINT_PAIRS)
    skipped = 0
    failed  = 0
    success = 0
    run_idx = 0

    print(f"\n{CYAN}{BOLD}{'='*62}{RESET}")
    print(f"{CYAN}{BOLD}  双调和方程 PINN 超参数批量实验{RESET}")
    print(f"{CYAN}{BOLD}  总计 {total} 组，已完成 {len(completed)} 组（将跳过）{RESET}")
    print(f"{CYAN}{BOLD}  结果文件: {CSV_FILE.name}{RESET}")
    print(f"{CYAN}{BOLD}{'='*62}{RESET}\n")

    for seed in RANDOM_SEEDS:
        for (n_coll, n_bnd) in POINT_PAIRS:
            run_idx += 1
            key = (seed, n_coll, n_bnd)

            
            if key in completed:
                skipped += 1
                print(
                    f"{YELLOW}[{run_idx:>3}/{total}] 跳过（已完成）"
                    f"  seed={seed}  N_COLL={n_coll}  N_BND={n_bnd}{RESET}"
                )
                continue

            print(f"\n{CYAN}{BOLD}{'─'*62}{RESET}")
            print(
                f"{CYAN}{BOLD}[{run_idx:>3}/{total}] 开始实验"
                f"  seed={seed}  N_COLL={n_coll}  N_BND={n_bnd}{RESET}"
            )
            print(f"{CYAN}{BOLD}{'─'*62}{RESET}\n")

            t0 = time.time()

            try:
                ok, metrics, err_msg = run_experiment(seed, n_coll, n_bnd)
                elapsed = time.time() - t0

                if ok:
                    
                    row = {
                        "random_seed":   seed,
                        "N_COLLOCATION": n_coll,
                        "N_BOUNDARY":    n_bnd,
                        **metrics,
                        "elapsed_sec": f"{elapsed:.1f}",
                        "timestamp":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    append_result(row)
                    success += 1
                    combo_str = metrics.get("combined_err", float("nan"))
                    if isinstance(combo_str, float):
                        combo_str = f"{combo_str:.4e}"
                    print(
                        f"\n{GREEN}{BOLD}[成功] 耗时 {elapsed:.0f}s"
                        f"  combined_err={combo_str}{RESET}"
                    )

                else:
                    
                    failed += 1
                    is_oom = (
                        "CUDA out of memory" in err_msg
                        or "OutOfMemoryError"  in err_msg
                        or "out of memory"     in err_msg.lower()
                    )
                    tag = "OOM" if is_oom else "ERROR"
                    print(
                        f"\n{RED}{BOLD}[{tag}] seed={seed}  N_COLL={n_coll}  N_BND={n_bnd}"
                        f"  → 已跳过{RESET}"
                    )
                    snippet = err_msg.strip()[-400:] if err_msg.strip() else "(无错误信息)"
                    print(f"{RED}  末尾错误信息:\n  {snippet}{RESET}")
                    log_failure(seed, n_coll, n_bnd, err_msg)

                    
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                    except Exception:
                        pass
                    gc.collect()

            except Exception as exc:
                
                elapsed = time.time() - t0
                failed += 1
                err_msg = f"{type(exc).__name__}: {exc}"
                print(f"\n{RED}{BOLD}[EXCEPTION] seed={seed}  N_COLL={n_coll}  N_BND={n_bnd}{RESET}")
                print(f"{RED}  {err_msg}{RESET}")
                log_failure(seed, n_coll, n_bnd, err_msg)
                gc.collect()

    
    print(f"\n{CYAN}{BOLD}{'='*62}{RESET}")
    print(f"{CYAN}{BOLD}  实验全部完成！{RESET}")
    print(f"{CYAN}{BOLD}  成功: {success}  跳过: {skipped}  失败: {failed}  / 共 {total}{RESET}")
    print(f"{CYAN}{BOLD}  结果已保存至: {CSV_FILE}{RESET}")
    if failed:
        print(f"{CYAN}{BOLD}  失败日志:      {FAIL_LOG}{RESET}")
    print(f"{CYAN}{BOLD}{'='*62}{RESET}\n")


if __name__ == "__main__":
    main()
