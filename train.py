from sklearn.impute import SimpleImputer
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42

X = pd.read_csv("X_train.csv")
y = pd.read_csv("y_train.csv")["target"]

copies = [f"feature_{i:02d}" for i in range(6, 16)]
dropper = ColumnTransformer([("drop", "drop", copies)], remainder="passthrough")

pipe = Pipeline([
    ("select", "passthrough"),
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", Ridge()),
])

select = ["passthrough", dropper]   # kopyalar kalsın / atılsın
alphas = np.logspace(-2, 3, 51)

grids = {
    "Linear": {"select": select, "model": [LinearRegression()]},
    "Ridge": {"select": select, "model": [Ridge()], "model__alpha": alphas},
    "Lasso": {"select": select, "model": [Lasso(max_iter=100000)],
              "model__alpha": alphas},
    "ElasticNet": {"select": select, "model": [ElasticNet(max_iter=100000)],
                   "model__alpha": alphas,
                   "model__l1_ratio": [0.2, 0.5, 0.8, 0.95]},
}

cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED)

best = None
for name, grid in grids.items():
    search = GridSearchCV(pipe, grid, cv=cv, scoring="r2", n_jobs=-1)
    search.fit(X, y)
    print(f"{name:10s} CV R2={search.best_score_:.4f}  "
          f"train R2={search.score(X, y):.4f}  "
          f"params={search.best_params_}")
    if best is None or search.best_score_ > best.best_score_:
        best = search

joblib.dump(best.best_estimator_, "model.joblib")
print("Kaydedildi:", best.best_estimator_)