import os
import time
import json
import yaml
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

from src.data import load_diadata_patients, build_temporal_splits, TrajectoryDataset
from src.models import DeepPatchTST, DeepBiGRUAttn, DeepResTCN, ClinicalCompositeQuantileLoss
from src.conformal import split_cqr_margin, online_aci_subject
from src.metrics import evaluate_subject, aggregate_metrics


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_gpu_model(name, model, train_loader, val_loader, cfg, device):
    model = model.to(device)
    criterion = ClinicalCompositeQuantileLoss(
        quantiles=tuple(cfg["quantiles"]),
        scale=cfg["glucose_scale"],
        hypo_thr=cfg["hypo_threshold"],
        hyper_thr=cfg["hyper_threshold"],
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_val = float("inf")
    ckpt_path = f"checkpoints/{name}_best.pt"
    history = {"train_loss": [], "val_loss": [], "val_rmse_60m": []}

    print(f"\n>>> Training {name} | Params: {count_params(model):,} | Batches/epoch: {len(train_loader)}")
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss_sum, n_tr = 0.0, 0

        pbar = tqdm(train_loader, desc=f"{name} Ep {epoch:02d}/{cfg['epochs']}", leave=False)
        for xb, yb in pbar:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                preds = model(xb)
                loss = criterion(preds, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            tr_loss_sum += loss.item() * xb.size(0)
            n_tr += xb.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        sched.step()
        tr_loss = tr_loss_sum / n_tr

        model.eval()
        va_loss_sum, sq_err_60, n_va = 0.0, 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    preds = model(xb)
                    loss = criterion(preds, yb)
                va_loss_sum += loss.item() * xb.size(0)
                diff60 = (preds[:, -1, 1] - yb[:, -1]) * cfg["glucose_scale"]
                sq_err_60 += torch.sum(diff60 ** 2).item()
                n_va += xb.size(0)

        va_loss = va_loss_sum / n_va
        va_rmse_60 = float(np.sqrt(sq_err_60 / n_va))
        vram_mb = torch.cuda.max_memory_allocated() / 1024**2
        dt = time.perf_counter() - t0

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_rmse_60m"].append(va_rmse_60)

        mark = ""
        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), ckpt_path)
            mark = " *best*"

        print(f"[{name}] Ep {epoch:02d}/{cfg['epochs']} | Train: {tr_loss:.4f} | Val: {va_loss:.4f} | Val RMSE(60m): {va_rmse_60:.2f} mg/dL | Peak VRAM: {vram_mb:.0f} MB | {dt:.1f}s{mark}")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model, history


@torch.no_grad()
def predict_trajectories(model, X: np.ndarray, device, scale=400.0, batch_size=1024):
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size] / scale).unsqueeze(-1).to(device)
        with torch.amp.autocast("cuda"):
            p = model(xb).float().cpu().numpy()
        outs.append(p)
    preds = np.concatenate(outs, axis=0) * scale
    return np.sort(preds, axis=-1)


def save_loss_plot(histories, path):
    plt.figure(figsize=(10, 4.2))
    for name, h in histories.items():
        plt.plot(h["val_rmse_60m"], lw=1.8, label=f"{name} Val RMSE (PH=60m)")
    plt.xlabel("Epoch")
    plt.ylabel("Validation RMSE (mg/dL)")
    plt.title("GPU Training Convergence on Real DiaData T1D Cohort (PH = 60 min)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_trace_plot(y_true, med, raw_lo, raw_hi, aci_lo, aci_hi, title, path):
    n = min(180, len(y_true))
    x = np.arange(n) * 5 / 60.0
    plt.figure(figsize=(11.5, 4.4))
    plt.plot(x, y_true[:n], color="#111827", lw=1.6, label="Ground Truth CGM (Real)")
    plt.plot(x, med[:n], color="#2563eb", lw=1.2, label="Median Forecast")
    plt.fill_between(x, raw_lo[:n], raw_hi[:n], color="#f59e0b", alpha=0.18, label="Raw [q10, q90]")
    plt.fill_between(x, aci_lo[:n], aci_hi[:n], color="#3b82f6", alpha=0.28, label="Online ACI 80% Band")
    plt.axhline(70.0, color="#dc2626", ls="--", lw=1.1, label="Hypoglycemia (70 mg/dL)")
    plt.xlabel("Test Time (Hours)")
    plt.ylabel("Blood Glucose (mg/dL)")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_summary_bars(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, ph in zip(axes, [30, 60]):
        sub = df[df["PH_min"] == ph]
        labels = [f"{r.Model}\n({r.Method})" for r in sub.itertuples()]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, sub["Coverage_mean"], width=0.35, color="#3b82f6", label="Coverage (%)")
        ax.bar(x + 0.18, sub["LB_Hypo_Sen"], width=0.35, color="#ef4444", label="Hypo Sensitivity (%)")
        ax.axhline(80.0, color="#111827", ls="--", lw=1.0, label="Target 80%")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_title(f"Real DiaData T1D — PH = {ph} min")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    with open("configs/heavy_diadata.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    patients = load_diadata_patients(cfg["data_dir"], cfg["max_patients"], cfg["min_readings_per_patient"])
    ds = build_temporal_splits(patients, cfg)

    train_loader = DataLoader(
        TrajectoryDataset(ds["X_train"], ds["y_train"], scale=cfg["glucose_scale"]),
        batch_size=cfg["batch_size"], shuffle=True, num_workers=2, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        TrajectoryDataset(ds["X_val"], ds["y_val"], scale=cfg["glucose_scale"]),
        batch_size=1024, shuffle=False, num_workers=2, pin_memory=True
    )

    models = {
        "DeepPatchTST": DeepPatchTST(seq_len=cfg["lookback_steps"], horizon=cfg["horizon_steps"]),
        "DeepBiGRUAttn": DeepBiGRUAttn(horizon=cfg["horizon_steps"]),
        "DeepResTCN": DeepResTCN(horizon=cfg["horizon_steps"]),
    }

    histories = {}
    full_results = {}
    rows = []

    for m_name, model in models.items():
        model, hist = train_gpu_model(m_name, model, train_loader, val_loader, cfg, device)
        histories[m_name] = hist

        cal_preds_all = predict_trajectories(model, ds["X_val"], device, scale=cfg["glucose_scale"])
        full_results[m_name] = {"params": count_params(model), "horizons": {}}

        for ph_min, step_idx in [(30, 5), (60, 11)]:
            cqr_margin = split_cqr_margin(
                cal_preds_all[:, step_idx, 0], cal_preds_all[:, step_idx, 2],
                ds["y_val"][:, step_idx], alpha=cfg["alpha"]
            )

            raw_m, cqr_m, aci_m = [], [], []
            saved_trace = False

            for pid, pdata in tqdm(ds["per_patient"].items(), desc=f"Eval {m_name} PH={ph_min}m", leave=False):
                p_cal = predict_trajectories(model, pdata["X_cal"], device, scale=cfg["glucose_scale"])[:, step_idx, :]
                p_te = predict_trajectories(model, pdata["X_test"], device, scale=cfg["glucose_scale"])[:, step_idx, :]
                y_cal = pdata["y_cal"][:, step_idx]
                y_te = pdata["y_test"][:, step_idx]

                raw_lo, med, raw_hi = p_te[:, 0], p_te[:, 1], p_te[:, 2]
                cqr_lo, cqr_hi = raw_lo - cqr_margin, raw_hi + cqr_margin
                aci_lo, aci_hi = online_aci_subject(
                    p_cal[:, 0], p_cal[:, 2], y_cal, raw_lo, raw_hi, y_te,
                    alpha=cfg["alpha"], lr=cfg["aci_lr"], window=cfg["aci_window"]
                )

                raw_m.append(evaluate_subject(y_te, med, raw_lo, raw_hi, ph_min, cfg["alpha"], cfg["hypo_threshold"]))
                cqr_m.append(evaluate_subject(y_te, med, cqr_lo, cqr_hi, ph_min, cfg["alpha"], cfg["hypo_threshold"]))
                aci_m.append(evaluate_subject(y_te, med, aci_lo, aci_hi, ph_min, cfg["alpha"], cfg["hypo_threshold"]))

                if (not saved_trace) and m_name == "DeepPatchTST" and (y_te < 70.0).sum() >= 5:
                    save_trace_plot(
                        y_te, med, raw_lo, raw_hi, aci_lo, aci_hi,
                        f"Real T1D Patient ({pid}) — {m_name} | PH = {ph_min} min",
                        f"outputs/trace_{m_name}_PH{ph_min}m.png"
                    )
                    saved_trace = True

            agg_raw, agg_cqr, agg_aci = aggregate_metrics(raw_m), aggregate_metrics(cqr_m), aggregate_metrics(aci_m)
            full_results[m_name]["horizons"][f"PH_{ph_min}m"] = {
                "cqr_margin_mgdl": round(cqr_margin, 2),
                "Raw": agg_raw, "Split_CQR": agg_cqr, "Online_ACI": agg_aci
            }

            for meth, agg in [("Raw", agg_raw), ("CQR", agg_cqr), ("ACI", agg_aci)]:
                rows.append({
                    "PH_min": ph_min,
                    "Model": m_name,
                    "Method": meth,
                    "RMSE": f"{agg['rmse']['mean']}±{agg['rmse']['std']}",
                    "TG_min": agg["tg"]["mean"],
                    "Coverage_mean": agg["coverage"]["mean"],
                    "Width_mgdl": agg["width"]["mean"],
                    "Winkler": agg["winkler"]["mean"],
                    "Med_Hypo_Sen": agg["med_hypo_sen"]["mean"],
                    "LB_Hypo_Sen": agg["lb_hypo_sen"]["mean"],
                    "LB_FAR": agg["lb_far"]["mean"],
                    "Clarke_AB": agg["zone_ab"]["mean"],
                })

    df = pd.DataFrame(rows)
    df.to_csv("outputs/summary_table.csv", index=False)
    with open("outputs/results.json", "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)

    save_loss_plot(histories, "outputs/gpu_training_curves.png")
    save_summary_bars(df, "outputs/calibration_comparison.png")

    print("\n================ FINAL REAL T1D BENCHMARK TABLE ================")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
