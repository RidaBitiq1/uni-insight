import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score


def audit_fairness(y_true, y_prob, group_series, threshold=0.5, thresholds_by_group=None):
    """Krahason normën e miratimit dhe recall-in mes grupeve (Urban vs Rural)."""
    rows = []
    for grp in ["Urban", "Rural"]:
        mask = (group_series.values == grp)
        t = thresholds_by_group[grp] if thresholds_by_group else threshold
        preds = (y_prob[mask] >= t).astype(int)
        rows.append({
            "Grupi": grp,
            "Pragu": t,
            "Shkalla e Miratimit (%)": round(preds.mean() * 100, 1),
            "Recall (%)": round(recall_score(y_true[mask], preds) * 100, 1),
            "Saktësia (%)": round(accuracy_score(y_true[mask], preds) * 100, 1),
        })
    df_fair = pd.DataFrame(rows)
    gap = abs(df_fair.loc[0, "Shkalla e Miratimit (%)"] - df_fair.loc[1, "Shkalla e Miratimit (%)"])
    return df_fair, round(gap, 1)


def find_mitigated_thresholds(y_val, y_prob_val, group_val, base_threshold=0.5):
    """Ul pabarazinë mes Urban dhe Rural duke rregulluar pragun për grupin e pafavorizuar."""
    best_rural_t = base_threshold
    best_gap = 999.0
    for t_r in np.linspace(0.30, base_threshold, 21):
        _, gap = audit_fairness(
            y_val, y_prob_val, group_val,
            thresholds_by_group={"Urban": base_threshold, "Rural": round(float(t_r), 2)}
        )
        if gap < best_gap:
            best_gap = gap
            best_rural_t = round(float(t_r), 2)
    return {"Urban": base_threshold, "Rural": best_rural_t}