from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt 
import numpy as np
from day62_xgboost_tuning import y_test, y_proba_best, X_train, best, y_train, X_test
from sklearn.calibration import CalibratedClassifierCV

# Original calibration curve (Uncalibrated)
prob_true_uncal, prob_pred_uncal = calibration_curve(y_test, y_proba_best, n_bins=10)

# Calibrate the model
# Note: cv="prefit" is used if the model is already trained, 
# otherwise CalibratedClassifierCV will re-fit 'best' on CV folds.
calibrated_xgb = CalibratedClassifierCV(best, method="isotonic", cv=5)
calibrated_xgb.fit(X_train, y_train)

y_prob_calibrated = calibrated_xgb.predict_proba(X_test)[:, 1]
print("Calibrated Probabilities:", y_prob_calibrated)

# Calibrated curve
prob_true_cal, prob_pred_cal = calibration_curve(y_test, y_prob_calibrated, n_bins=10)

plt.figure(figsize=(8, 6))
plt.plot(prob_pred_uncal, prob_true_uncal, marker='s', label='Uncalibrated XGB', linestyle='--')
plt.plot(prob_pred_cal, prob_true_cal, marker='o', label='Calibrated (Isotonic)')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly Calibrated')

plt.xlabel("Predicted Probability")
plt.ylabel("True Probability")
plt.title("Calibration Curve (Reliability Diagram)")
plt.legend()
plt.show()
