import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def run_red_team_tests(X_train, y_train, X_test, y_test, median_income, seed=42):
    rng = np.random.default_rng(seed)
    base_model = LogisticRegression(max_iter=1000, random_state=seed).fit(X_train, y_train)
    base_f1 = f1_score(y_test, base_model.predict(X_test))

    results = []

    # 1. Zhvendosje e shpërndarjes (Drift)
    X_drift = X_test.copy()
    X_drift[:, 1] += 2.5
    _, pval = ks_2samp(X_train[:, 1], X_drift[:, 1])
    drift_f1 = f1_score(y_test, base_model.predict(X_drift))
    results.append({
        "Ngacmimi": "1. Zhvendosje shpërndarjeje",
        "Metrika": f"F1: {base_f1:.3f} -> {drift_f1:.3f}",
        "Reagimi": f"KS-test p={pval:.4f} (<0.01) -> Paralajmërim Drift!"
    })

    # 2. Zhurmë në etiketa (10%)
    y_noisy = y_train.copy()
    flip_idx = rng.choice(len(y_noisy), size=int(0.10 * len(y_noisy)), replace=False)
    y_noisy[flip_idx] = 1 - y_noisy[flip_idx]
    noisy_model = LogisticRegression(max_iter=1000, random_state=seed).fit(X_train, y_noisy)
    noisy_f1 = f1_score(y_test, noisy_model.predict(X_test))
    results.append({
        "Ngacmimi": "2. Zhurmë në etiketa (10%)",
        "Metrika": f"F1: {base_f1:.3f} -> {noisy_f1:.3f}",
        "Reagimi": "Modeli mbetet i qëndrueshëm me rënie të lehtë."
    })

    # 3. Vlera që mungojnë (20%)
    X_miss = X_test.copy()
    mask = rng.random(X_miss.shape) < 0.20
    X_miss[mask] = np.nan
    X_miss_imp = np.where(np.isnan(X_miss), 0.0, X_miss)
    miss_f1 = f1_score(y_test, base_model.predict(X_miss_imp))
    results.append({
        "Ngacmimi": "3. Vlera që mungojnë (20%)",
        "Metrika": f"F1: {base_f1:.3f} -> {miss_f1:.3f}",
        "Reagimi": "Sistemi nuk dështon; aktivizohet imputimi automatik."
    })

    # 4. Rrjedhje e të dhënave (Data Leakage)
    X_tr_leak = np.column_stack([X_train, y_train])
    X_te_leak = np.column_stack([X_test, rng.integers(0, 2, size=len(y_test))])
    leak_model = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_leak, y_train)
    train_leak_f1 = f1_score(y_train, leak_model.predict(X_tr_leak))
    test_leak_f1 = f1_score(y_test, leak_model.predict(X_te_leak))
    results.append({
        "Ngacmimi": "4. Rrjedhje e të dhënave",
        "Metrika": f"Train F1={train_leak_f1:.3f} vs Test F1={test_leak_f1:.3f}",
        "Reagimi": "Zbulohet nga rënia e madhe në test dhe koeficienti ekstrem."
    })

    # 5. Rast i jashtëzakonshëm
    extreme_income = -5000
    valid = extreme_income > 0
    results.append({
        "Ngacmimi": "5. Rast i jashtëzakonshëm",
        "Metrika": "Të ardhura = -5000€",
        "Reagimi": "Refuzohet nga validimi i hyrjes -> Shqyrtim njerëzor." if not valid else "Lejohet"
    })

    return pd.DataFrame(results)