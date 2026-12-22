import numpy as np


def split_cqr_margin(cal_lo: np.ndarray, cal_hi: np.ndarray, cal_y: np.ndarray, alpha: float = 0.2) -> float:
    scores = np.maximum(cal_lo - cal_y, cal_y - cal_hi)
    n = len(scores)
    q_lvl = float(np.clip(np.ceil((n + 1) * (1.0 - alpha)) / n, 0.0, 1.0))
    return float(np.quantile(scores, q_lvl))


def online_aci_subject(cal_lo: np.ndarray, cal_hi: np.ndarray, cal_y: np.ndarray,
                       test_lo: np.ndarray, test_hi: np.ndarray, test_y: np.ndarray,
                       alpha: float = 0.2, lr: float = 0.05, window: int = 250):
    init_scores = np.maximum(cal_lo - cal_y, cal_y - cal_hi)
    buf = np.array(init_scores[-window:], dtype=np.float32)
    n_buf = len(buf)
    ptr = 0
    alpha_t = alpha

    lo_out = np.empty_like(test_lo)
    hi_out = np.empty_like(test_hi)

    for i in range(len(test_y)):
        q_lvl = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
        margin = float(np.quantile(buf, q_lvl))
        lo_adj = test_lo[i] - margin
        hi_adj = test_hi[i] + margin
        lo_out[i] = lo_adj
        hi_out[i] = hi_adj

        inside = (test_y[i] >= lo_adj) and (test_y[i] <= hi_adj)
        err_t = 0.0 if inside else 1.0
        alpha_t = float(np.clip(alpha_t + lr * (alpha - err_t), 0.005, 0.5))

        new_score = max(test_lo[i] - test_y[i], test_y[i] - test_hi[i])
        if n_buf < window:
            buf = np.append(buf, np.float32(new_score))
            n_buf += 1
        else:
            buf[ptr] = new_score
            ptr = (ptr + 1) % window

    return lo_out, hi_out
