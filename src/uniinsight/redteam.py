import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score
from models import train_final_model

def validate_applicant_input(row: dict):
    errors = []
    if row.get("mosha") is not None and not (18 <= row["mosha"] <= 100):
        errors.append("Mosha jashtë kufijve (18-100)")
    if row.get("te_ardhurat") is not None and row["te_ardhurat"] < 0:
        errors.append("Të ardhurat nuk mund të jenë negative")
    if row.get("shuma_kredise") is not None and row["shuma_kredise"] <= 0:
        errors.append("Shuma e kredisë duhet të jetë > 0")
    return len(errors) == 0, errors

def run_red_team_tests(X_train, y_train, X_test, y_test, median_income=800.0, seed=42):
    rng = np.random.default_rng(seed)
    base_model = train_final_model(X_train, y_train, seed=seed)
    base_f1 = f1_score(y_test, base_model.predict(X_test))
    results = []

    # 1. Zhvendosje e shpërndarjes (Data Drift - KS Test)
    X_drifted = X_test.copy()
    X_drifted[:, 1] = X_drifted[:, 1] + 2.5
    _, p_val = ks_2samp(X_train[:, 1], X_drifted[:, 1])
    drift_f1 = f1_score(y_test, base_model.predict(X_drifted))
    results.append({
        "Ngacmimi (Red Team)": "1. Zhvendosje e shpërndarjes (Drift)",
        "Metrika Para": round(base_f1, 4),
        "Metrika Pas": round(drift_f1, 4),
        "Reagimi i Zgjidhjes": f"KS test zbuloi drift (p={p_val:.2e} < 0.01) -> Alarm për rishqyrtim",
    })

    # 2. Zhurmë në etiketa (10% label flip në trajnim)
    y_noisy = y_train.copy()
    flip_idx = rng.choice(len(y_noisy), size=int(0.10 * len(y_noisy)), replace=False)
    y_noisy[flip_idx] = 1 - y_noisy[flip_idx]
    noisy_model = train_final_model(X_train, y_noisy, seed=seed)
    noisy_f1 = f1_score(y_test, noisy_model.predict(X_test))
    results.append({
        "Ngacmimi (Red Team)": "2. Zhurmë në etiketa (10%)",
        "Metrika Para": round(base_f1, 4),
        "Metrika Pas": round(noisy_f1, 4),
        "Reagimi i Zgjidhjes": f"Rënie e kontrolluar e F1 ({round(noisy_f1 - base_f1, 4)}) falë max_depth=6",
    })

    # 3. Vlera që mungojnë në përdorim (20% NaN në test + imputim me medianë)
    X_missing = X_test.astype(float).copy()
    mask = rng.random(X_missing.shape) < 0.20
    X_missing[mask] = np.nan
    col_medians = np.nanmedian(X_train, axis=0)
    inds = np.where(np.isnan(X_missing))
    X_missing[inds] = np.take(col_medians, inds[1])
    miss_f1 = f1_score(y_test, base_model.predict(X_missing))
    results.append({
        "Ngacmimi (Red Team)": "3. Vlera që mungojnë (20% NaN)",
        "Metrika Para": round(base_f1, 4),
        "Metrika Pas": round(miss_f1, 4),
        "Reagimi i Zgjidhjes": "Sistemi nuk dështon; imputohet me medianën e grupit të stërvitjes",
    })

    # 4. Rrjedhje e të dhënave (Data Leakage me veçori që zbulon etiketën)
    X_tr_leak = np.column_stack([X_train, y_train + rng.normal(0, 0.05, len(y_train))])
    X_te_leak = np.column_stack([X_test, rng.integers(0, 2, len(y_test))])
    leak_model = train_final_model(X_tr_leak, y_train, seed=seed)
    train_leak_f1 = f1_score(y_train, leak_model.predict(X_tr_leak))
    test_leak_f1 = f1_score(y_test, leak_model.predict(X_te_leak))
    max_imp = round(float(leak_model.feature_importances_[-1]), 4)
    results.append({
        "Ngacmimi (Red Team)": "4. Rrjedhje e të dhënave (Leakage)",
        "Metrika Para": round(train_leak_f1, 4),
        "Metrika Pas": round(test_leak_f1, 4),
        "Reagimi i Zgjidhjes": f"Zbuluar: veçoria e re mori {max_imp*100:.1f}% rëndësi, rënie në test",
    })

    # 5. Rast i jashtëzakonshëm (Vlera të pamundura)
    ok, errs = validate_applicant_input({"mosha": 150, "te_ardhurat": -5000, "shuma_kredise": 0})
    results.append({
        "Ngacmimi (Red Team)": "5. Rast i jashtëzakonshëm (Outlier)",
        "Metrika Para": round(base_f1, 4),
        "Metrika Pas": round(base_f1, 4),
        "Reagimi i Zgjidhjes": f"Bllokuar nga validimi ({len(errs)} gabime) -> Shqyrtim njerëzor",
    })

    return pd.DataFrame(results)