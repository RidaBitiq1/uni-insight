import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV, learning_curve

def compare_models(X_train, y_train, seed=42):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    models = {
        "Baseline (Shumica)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Neural Network (MLP - R2.6)": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=seed),
    }
    rows = []
    for name, clf in models.items():
        f1 = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1")
        auc = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc")
        rows.append({
            "Modeli": name,
            "F1 Mean": round(f1.mean(), 4),
            "F1 Std": round(f1.std(), 4),
            "ROC-AUC Mean": round(auc.mean(), 4),
            "ROC-AUC Std": round(auc.std(), 4),
        })
    return pd.DataFrame(rows)

def tune_best_model(X_train, y_train, seed=42):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    param_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [4, 6, 8],
        "min_samples_split": [2, 5],
    }
    grid = GridSearchCV(RandomForestClassifier(random_state=seed), param_grid, cv=cv, scoring="f1")
    grid.fit(X_train, y_train)
    train_sizes, train_scores, val_scores = learning_curve(
        grid.best_estimator_, X_train, y_train, cv=cv, scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 5), random_state=seed
    )
    return {
        "best_params": grid.best_params_,
        "best_cv_f1": round(grid.best_score_, 4),
        "train_sizes": train_sizes,
        "train_mean": train_scores.mean(axis=1),
        "val_mean": val_scores.mean(axis=1),
    }

def train_final_model(X_train, y_train, seed=42):
    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed)
    clf.fit(X_train, y_train)
    return clf

def run_customer_clustering(X_train, n_clusters=3, seed=42):
    inertias, silhouettes = {}, {}
    for k in range(2, 6):
        km_tmp = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X_train)
        inertias[k] = round(float(km_tmp.inertia_), 2)
        silhouettes[k] = round(float(silhouette_score(X_train, km_tmp.labels_)), 4)

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    labels = km.fit_predict(X_train)
    pca = PCA(n_components=2, random_state=seed)
    coords_2d = pca.fit_transform(X_train)
    return {
        "labels": labels,
        "coords_2d": coords_2d,
        "explained_variance": np.round(pca.explained_variance_ratio_, 4).tolist(),
        "inertias": inertias,
        "silhouettes": silhouettes,
    }