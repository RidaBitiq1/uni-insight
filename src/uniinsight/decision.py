import numpy as np
import pandas as pd


def optimize_cost_threshold(y_val, y_prob_val, cost_fp=500, cost_fn=100):
    """
    FP (500€): Miratohet gabimisht një klient që nuk e kthen kredinë (humbje kapitali).
    FN (100€): Refuzohet gabimisht një klient i mirë (humbje fitimi nga interesi).
    """
    thresholds = np.linspace(0.10, 0.90, 81)
    costs = []
    for t in thresholds:
        preds = (y_prob_val >= t).astype(int)
        fp = ((preds == 1) & (y_val == 0)).sum()
        fn = ((preds == 0) & (y_val == 1)).sum()
        costs.append(cost_fp * fp + cost_fn * fn)
    best_idx = int(np.argmin(costs))
    return round(float(thresholds[best_idx]), 2), int(costs[best_idx]), thresholds, costs


def explain_and_recommend(model, scaler, features, applicant_dict, threshold=0.5):
    """Shpjegon faktorët kryesorë dhe jep vendimin e rekomanduar."""
    row_df = pd.DataFrame([applicant_dict])[features]
    x_sc = scaler.transform(row_df)
    prob = float(model.predict_proba(x_sc)[0, 1])
    if hasattr(model, "coef_"):
        contribs = model.coef_[0] * x_sc[0]
    elif hasattr(model, "feature_importances_"):
        contribs = model.feature_importances_ * x_sc[0]
    else:
        contribs = np.abs(x_sc[0])
# Për MLP ose modele të tjera pa coef_ / feature_importances_
        contribs = np.abs(x_sc[0])
    factor_pairs = sorted(zip(features, contribs), key=lambda x: abs(x[1]), reverse=True)
    top_factors = [
        f"{name}: {'+' if val >= 0 else ''}{val:.2f}" for name, val in factor_pairs[:3]
    ]

    decision = "MIRATOHET KREDIA" if prob >= threshold else "REFUZOHET KREDIA"
    return {
        "probabiliteti": round(prob, 3),
        "pragu": threshold,
        "vendimi": decision,
        "faktoret_kryesore": top_factors,
    }
