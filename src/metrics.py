import numpy as np


def compute_time_gain(y_true: np.ndarray, y_pred: np.ndarray, ph_min: int, dt_min: int = 5) -> float:
    max_k = ph_min // dt_min
    best_k, best_mse = 0, np.inf
    for k in range(max_k + 1):
        if k == 0:
            mse = float(np.mean((y_true - y_pred) ** 2))
        else:
            mse = float(np.mean((y_true[k:] - y_pred[:-k]) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_k = k
    return float(ph_min - best_k * dt_min)


def winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.2) -> float:
    width = hi - lo
    pen = (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    return float(np.mean(width + pen))


def clarke_zones(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    ref, pred = y_true, y_pred
    zone_a = ((ref <= 70) & (pred <= 70)) | (np.abs(pred - ref) <= 0.2 * ref)
    zone_d = ((ref <= 70) & (pred > 70) & (pred <= 180)) | ((ref >= 240) & (pred >= 70) & (pred <= 180))
    zone_e = ((ref >= 180) & (pred <= 70)) | ((ref <= 70) & (pred >= 180))
    zone_ab = (~zone_d) & (~zone_e)
    return {
        "zone_a": float(np.mean(zone_a) * 100.0),
        "zone_ab": float(np.mean(zone_ab) * 100.0),
        "zone_de": float(np.mean(zone_d | zone_e) * 100.0),
    }


def evaluate_subject(y_true, med, lo, hi, ph_min: int, alpha: float = 0.2, hypo_thr: float = 70.0) -> dict:
    err = med - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mard = float(np.mean(np.abs(err) / np.maximum(y_true, 1.0)) * 100.0)
    tg = compute_time_gain(y_true, med, ph_min=ph_min, dt_min=5)

    coverage = float(np.mean((y_true >= lo) & (y_true <= hi)) * 100.0)
    width = float(np.mean(hi - lo))
    winkler = winkler_score(y_true, lo, hi, alpha=alpha)

    hypo_truth = y_true < hypo_thr

    def sen_far(alert):
        sen = float(alert[hypo_truth].mean() * 100.0) if hypo_truth.any() else np.nan
        far = float(alert[~hypo_truth].mean() * 100.0) if (~hypo_truth).any() else np.nan
        return sen, far

    med_sen, med_far = sen_far(med < hypo_thr)
    lb_sen, lb_far = sen_far(lo < hypo_thr)
    cz = clarke_zones(y_true, med)

    return {
        "rmse": rmse, "mae": mae, "mard": mard, "tg": tg,
        "coverage": coverage, "width": width, "winkler": winkler,
        "med_hypo_sen": med_sen, "med_far": med_far,
        "lb_hypo_sen": lb_sen, "lb_far": lb_far,
        "zone_a": cz["zone_a"], "zone_ab": cz["zone_ab"], "zone_de": cz["zone_de"],
    }


def aggregate_metrics(items: list) -> dict:
    out = {}
    for k in items[0].keys():
        arr = np.array([m[k] for m in items], dtype=np.float64)
        arr = arr[~np.isnan(arr)]
        out[k] = {
            "mean": round(float(np.mean(arr)), 2) if len(arr) else None,
            "std": round(float(np.std(arr)), 2) if len(arr) else None,
        }
    return out
