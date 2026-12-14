import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier


def compare_models(X_train, y_train, seed=42):
    models = {
        "Baseline (Shumica)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Neural Network (MLP - R2.6)": MLPClassifier(
            hidden_layer_sizes=(32, 16), max_iter=1500, random_state=seed
        ),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    for name, clf in models.items():
        f1 = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1")
        auc = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc")
        rows.append({
            "Modeli": name,
            "F1 Mean": round(float(f1.mean()), 4),
            "F1 Std": round(float(f1.std()), 4),
            "ROC-AUC Mean": round(float(auc.mean()), 4),
            "ROC-AUC Std": round(float(auc.std()), 4),
        })
    return pd.DataFrame(rows)


def tune_best_model(X_train, y_train, seed=42):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [4, 6, 8],
        "min_samples_split": [2, 5],
    }
    grid = GridSearchCV(
        RandomForestClassifier(random_state=seed),
        param_grid=param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    train_sizes, train_scores, val_scores = learning_curve(
        grid.best_estimator_,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=-1,
    )

    return {
        "best_estimator": grid.best_estimator_,
        "best_params": grid.best_params_,
        "best_cv_f1": round(float(grid.best_score_), 4),
        "train_sizes": train_sizes,
        "train_mean": train_scores.mean(axis=1),
        "val_mean": val_scores.mean(axis=1),
    }


def train_final_model(X_train, y_train, seed=42):
    model = RandomForestClassifier(
        n_estimators=50, max_depth=8, min_samples_split=2, random_state=seed
    )
    model.fit(X_train, y_train)
    return model


def run_customer_clustering(X_train, n_clusters=3, seed=42):
    silhouettes = {}
    for k in range(2, 6):
        km_k = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels_k = km_k.fit_predict(X_train)
        silhouettes[k] = round(float(silhouette_score(X_train, labels_k)), 4)

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(X_train)

    pca = PCA(n_components=2, random_state=seed)
    coords_2d = pca.fit_transform(X_train)

    return {
        "labels": labels,
        "silhouettes": silhouettes,
        "coords_2d": coords_2d,
        "explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
    }
