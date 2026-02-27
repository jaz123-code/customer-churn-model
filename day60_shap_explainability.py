import shap 
from day50_tree_models import rf, X_test
import matplotlib.pyplot as plt

# Use trained random Forest 
explainer=shap.TreeExplainer(rf)

# Calculate shap values 
# For Random Forest in SHAP, shap_values is often a list [negative_class, positive_class]
shap_values=explainer.shap_values(X_test)
print(shap_values)

# Summary plot for the positive class (Churn = 1)
shap.summary_plot(shap_values[:, :, 1], X_test)

# Force plot for the first prediction
shap.initjs()
force_plot = shap.force_plot(
    explainer.expected_value[1], 
    shap_values[0, :, 1], 
    X_test.iloc[0],
    matplotlib=True
)
