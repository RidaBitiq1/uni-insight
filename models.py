import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier


def compare_models(X_train, y_train, seed=42):
    models = {
        "Baseline (Klasa Shumicë)": DummyClassifier(strategy="most_frequent"),
        "Regresion Logjistik": LogisticRegression(max_iter=1000, random_state=seed),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Pemë Vendimi": DecisionTreeClassifier(max_depth=5, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed),
        "Rrjet Nervor (MLP)": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=seed),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    for name, clf in models.items():
        f1 = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1")
        auc = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc")
        rows.append({
            "Modeli": name,
            "F1 (Mes ± Std)": f"{f1.mean():.3f} ± {f1.std():.3f}",
            "ROC-AUC (Mes ± Std)": f"{auc.mean():.3f} ± {auc.std():.3f}",
            "f1_mean": f1.mean(),
        })
    return pd.DataFrame(rows).sort_values("f1_mean", ascending=False).drop(columns=["f1_mean"])


def train_final_model(X_train, y_train, seed=42):
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(X_train, y_train)
    return model


def run_customer_clustering(X_train_raw, n_clusters=3, seed=42):
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    clusters = km.fit_predict(X_train_raw)
    df_c = X_train_raw.copy()
    df_c["Klasteri"] = clusters
    profile = df_c.groupby("Klasteri").mean().round(2)
    return clusters, profile