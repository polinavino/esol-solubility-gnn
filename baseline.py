import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import deepchem as dc
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load with Morgan fingerprint featurizer instead of graph
print("Loading ESOL with fingerprint featurizer...")
tasks, datasets, transformers = dc.molnet.load_delaney(featurizer='ECFP', splitter='scaffold')
train_dc, valid_dc, test_dc = datasets

X_train, y_train = train_dc.X, train_dc.y.flatten()
X_test, y_test = test_dc.X, test_dc.y.flatten()

# Random Forest on Morgan fingerprints - the standard baseline
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
preds = rf.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)
print(f"Random Forest + ECFP Fingerprints")
print(f"Test RMSE: {rmse:.4f} | Test R2: {r2:.4f}")
