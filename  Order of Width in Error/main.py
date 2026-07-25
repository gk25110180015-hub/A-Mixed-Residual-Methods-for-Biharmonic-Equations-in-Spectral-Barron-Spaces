import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
torch.cuda.init() 
import numpy as np
from scipy.stats import qmc
import torch.nn as nn
import torch.nn.functional as F
import time
from data import *
from loss import *
from FFN import  *
from utility import *
torch.set_default_dtype(torch.float64)
if __name__ == "__main__":
    import argparse
    import json
    import random as py_random

    parser = argparse.ArgumentParser(description="双调和 PINN 训练")
    parser.add_argument("--random-seed", type=int, default=42, help="全局与数据采样随机种子")
    parser.add_argument("--hidden-features", type=int, default=800, help="FFN 隐藏层宽度")
    parser.add_argument(
        "--results-json",
        type=str,
        default="",
        help="若指定路径，训练结束后将指标写入该 JSON 文件（供外部调参脚本解析）",
    )
    args = parser.parse_args()

    py_random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.random_seed)
        torch.cuda.manual_seed_all(args.random_seed)

    DIM = 2
    N_COLLOCATION = 6000  
    N_BOUNDARY = 1500  
    

    HIDDEN_LAYERS = 0
    HIDDEN_FEATURES = args.hidden_features

    LEARNING_RATE = 1e-3
    EPOCHS = 50000
    LOG_INTERVAL = 500
    activ='relu3'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"训练使用设备: {device}")

    data_generator = BiharmonicPINNDataGenerator(
        n_collocation=N_COLLOCATION,
        n_boundary=N_BOUNDARY,
        dim=DIM,
        domain_bounds=(-1.0, 1.0),
        device=device,
        rng_seed=args.random_seed,
    )

    
    model_u = FFN(
        input_dim=DIM,
        output_dim=1,
        hidden_layers=HIDDEN_LAYERS,
        hidden_features=HIDDEN_FEATURES,activation=activ
    ).to(device)

    model_p = FFN(
        input_dim=DIM,
        output_dim=1,
        hidden_layers=HIDDEN_LAYERS,
        hidden_features=HIDDEN_FEATURES,activation=activ
    ).to(device)

    params = list(model_u.parameters()) + list(model_p.parameters())
    optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', factor=0.5, patience=1000)

    error_u = []
    error_grad_u = []
    error_lap_u = []  
    error_grad_lap_u = []  
    error_biharmonic = []  

    
    ADAM_EPOCHS = 10000 
    for epoch in range(1, ADAM_EPOCHS + 1):
        model_u.train()
        model_p.train()
        optimizer.zero_grad()

        losses = calculate_loss(model_u, model_p, data_generator)
        total_loss = losses["total_loss"]
        total_loss.backward()
        optimizer.step()
        scheduler.step(total_loss)

        if epoch % LOG_INTERVAL == 0:
            model_u.eval()
            model_p.eval()
            u_rel_err = calculate_relative_l2_error(model_u, DIM, device)
            grad_u_rel_err = calculate_grad_u_relative_l2_error(model_u, DIM, device)
            lap_u_rel_err = calculate_lap_u_relative_l2_error(model_p, DIM, device)
            grad_lap_u_rel_err = calculate_grad_lap_u_relative_l2_error(model_p, DIM, device)
            bihar_u_rel_err = calculate_biharmonic_u_relative_l2_error(model_p, DIM, device)


            current_loss = calculate_loss(model_u, model_p, data_generator)["total_loss"]

            print(f"[Adam] Step {epoch :6d} | L_tot: {current_loss:7.1e} | "
                  f"Err u: {u_rel_err:6.1e} | ∇u: {grad_u_rel_err:6.1e} | "
                  f"Δu: {lap_u_rel_err:6.1e} | ∇Δu: {grad_lap_u_rel_err:6.1e} | Δ^2u: {bihar_u_rel_err:6.1e}")

    
    print("\n========== 切换至 L-BFGS 优化器 ==========")
    
    lbfgs_optimizer = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=20,  
        tolerance_grad=1e-11,
        tolerance_change=1e-11,
        history_size=100,
        line_search_fn="strong_wolfe"
    )

    LBFGS_EPOCHS = 10000  

    for epoch in range(1, LBFGS_EPOCHS + 1):
        def closure():

            lbfgs_optimizer.zero_grad()
            losses = calculate_loss(model_u, model_p, data_generator)
            loss = losses["total_loss"]
            loss.backward()
            return loss


        lbfgs_optimizer.step(closure)

        if epoch % (LOG_INTERVAL // 20) == 0:  
            model_u.eval()
            model_p.eval()

            
            u_rel_err = calculate_relative_l2_error(model_u, DIM, device)
            grad_u_rel_err = calculate_grad_u_relative_l2_error(model_u, DIM, device)
            lap_u_rel_err = calculate_lap_u_relative_l2_error(model_p, DIM, device)
            grad_lap_u_rel_err = calculate_grad_lap_u_relative_l2_error(model_p, DIM, device)
            bihar_u_rel_err = calculate_biharmonic_u_relative_l2_error(model_p, DIM, device)

           

            current_loss = calculate_loss(model_u, model_p, data_generator)["total_loss"]

            print(f"[LBFGS] Step {epoch * 20:6d} | L_tot: {current_loss:7.1e} | "
                  f"Err u: {u_rel_err:6.1e} | ∇u: {grad_u_rel_err:6.1e} | "
                  f"Δu: {lap_u_rel_err:6.1e} | ∇Δu: {grad_lap_u_rel_err:6.1e} | Δ^2u: {bihar_u_rel_err:6.1e}")
            model_u.train()
            model_p.train()
            if current_loss.item() < 1e-10:
                print('L-BFGS converged early.')
                break

       
    model_u.eval()
    model_p.eval()

    def _to_float(x):
        if hasattr(x, "detach"):
            return float(x.detach().cpu().item())
        return float(x)

   
    final_err_u = calculate_relative_l2_error(model_u, DIM, device)
    final_err_grad_u = calculate_grad_u_relative_l2_error(model_u, DIM, device)
    final_err_lap_u = calculate_lap_u_relative_l2_error(model_p, DIM, device)
    final_err_grad_lap_u = calculate_grad_lap_u_relative_l2_error(model_p, DIM, device)
    final_err_biharm = calculate_biharmonic_u_relative_l2_error(model_p, DIM, device)
    final_total_loss = calculate_loss(model_u, model_p, data_generator)["total_loss"].detach()

    print("\n--- Final Errors ---")
    print(f"Relative L2 Error for u: {final_err_u:.2e}")
    print(f"Relative L2 Error for ∇u: {final_err_grad_u:.2e}")
    print(f"Relative L2 Error for Δu: {final_err_lap_u:.2e}")
    print(f"Relative L2 Error for ∇(Δu): {final_err_grad_lap_u:.2e}")
    print(f"Relative L2 Error for Δ^2u: {final_err_biharm:.2e}")

   
    print("\n========== 最终综合指标评估 ==========")
    combined_err, details = calculate_combined_evaluation_error(
        model_u, model_p, DIM, device, min_bound=-1.0, max_bound=1.0
    )

    print(f"综合误差 (Combined Metric): {combined_err:.4e}")
    print(f"  └─ H1 Error (phi0 vs u): {details['H1_Error_Sq']:.4e}")
    print(f"  └─ Lap Error (Delta phi0 vs Delta u): {details['Lap_Phi0_Error_Sq']:.4e}")
    print(f"  └─ Lap Error (Delta phi1 vs Delta^2 u): {details['Lap_Phi1_Error_Sq']:.4e}")
    print(f"  └─ Consistency (phi1 vs Delta u): {details['Phi1_Consistency_Sq']:.4e}")

    if args.results_json:
        out = {
            "random_seed": int(args.random_seed),
            "HIDDEN_FEATURES": int(HIDDEN_FEATURES),
            "final_total_loss": _to_float(final_total_loss),
            "err_u": _to_float(final_err_u),
            "err_grad_u": _to_float(final_err_grad_u),
            "err_lap_u": _to_float(final_err_lap_u),
            "err_grad_lap_u": _to_float(final_err_grad_lap_u),
            "err_biharmonic": _to_float(final_err_biharm),
            "combined_err": _to_float(combined_err),
            "H1_Error_Sq": _to_float(details["H1_Error_Sq"]),
            "Lap_Phi0_Error_Sq": _to_float(details["Lap_Phi0_Error_Sq"]),
            "Lap_Phi1_Error_Sq": _to_float(details["Lap_Phi1_Error_Sq"]),
            "Phi1_Consistency_Sq": _to_float(details["Phi1_Consistency_Sq"]),
        }
        with open(args.results_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    
