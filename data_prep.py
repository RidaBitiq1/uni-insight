import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def generate_loan_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Gjeneron të dhëna fiktive/sintetike për aplikime kredie (pa të dhëna reale)."""
    rng = np.random.default_rng(seed)

    mosha = rng.integers(21, 65, size=n_samples)
    te_ardhurat = rng.normal(1200, 450, size=n_samples).clip(350, 4000).round(0)
    shuma_kredise = rng.normal(8000, 4000, size=n_samples).clip(1000, 30000).round(0)
    kohezgjatja_muaj = rng.choice([12, 24, 36, 48, 60], size=n_samples)
    historia_kreditore = rng.choice([0, 1], size=n_samples, p=[0.25, 0.75])
    rajoni = rng.choice(["Urban", "Rural"], size=n_samples, p=[0.6, 0.4])

    # Formula e brendshme e vendimit me zhurmë të vogël
    raporti_kestit = (shuma_kredise / kohezgjatja_muaj) / te_ardhurat
    score = (
        2.5 * historia_kreditore
        - 4.0 * raporti_kestit
        + 0.0008 * te_ardhurat
        + np.where(rajoni == "Urban", 0.35, 0.0)
        + rng.normal(0, 0.4, size=n_samples)
    )
    miratuar = (score > 0.8).astype(int)

    df = pd.DataFrame({
        "mosha": mosha,
        "te_ardhurat": te_ardhurat,
        "shuma_kredise": shuma_kredise,
        "kohezgjatja_muaj": kohezgjatja_muaj,
        "historia_kreditore": historia_kreditore,
        "rajoni": rajoni,
        "miratuar": miratuar,
    })

    # Shtojmë 3% vlera që mungojnë për të testuar pastrimin (R1.4)
    missing_idx = rng.choice(n_samples, size=int(0.03 * n_samples), replace=False)
    df.loc[missing_idx, "te_ardhurat"] = np.nan
    return df


def prepare_splits(df: pd.DataFrame, seed: int = 42):
    """Ndan të dhënat në train (60%), val (20%), test (20%) PARA shkallëzimit dhe imputimit."""
    df_clean = df.copy()
    df_clean["rajoni_kod"] = (df_clean["rajoni"] == "Urban").astype(int)

    features = ["mosha", "te_ardhurat", "shuma_kredise", "kohezgjatja_muaj", "historia_kreditore", "rajoni_kod"]
    X = df_clean[features].copy()
    y = df_clean["miratuar"].values

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=seed)

    # Imputimi dhe shkallëzimi mësohen VETËM mbi X_train (pa leakage)
    median_income = X_train["te_ardhurat"].median()
    for split in (X_train, X_val, X_test):
        split["te_ardhurat"] = split["te_ardhurat"].fillna(median_income)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    return {
        "X_train": X_train_sc, "y_train": y_train,
        "X_val": X_val_sc, "y_val": y_val,
        "X_test": X_test_sc, "y_test": y_test,
        "X_train_raw": X_train, "X_val_raw": X_val, "X_test_raw": X_test,
        "scaler": scaler, "median_income": median_income, "features": features
    }