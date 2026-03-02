import os
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression

os.makedirs(".model", exist_ok=True)

rng = np.random.default_rng(42)
X = rng.normal(size=(2000, 20))
y = (X[:, 0] + 0.5 * X[:, 1] - 0.25 > 0).astype(int)

clf = LogisticRegression(max_iter=500)
clf.fit(X, y)

joblib.dump(clf, ".model/model.joblib")
print("Saved .model/model.joblib")