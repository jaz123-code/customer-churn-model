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

# Force plot for the first prediction (with error handling for IPython)
try:
    import ipython
    shap.initjs()
    force_plot = shap.force_plot(
        explainer.expected_value[1], 
        shap_values[0, :, 1], 
        X_test.iloc[0],
        matplotlib=True
    )
except ImportError:
    print("Note: IPython not installed. Skipping interactive force plot.")
    # Save a static force plot instead
    plt.figure(figsize=(20, 4))
    shap.force_plot(
        explainer.expected_value[1], 
        shap_values[0, :, 1], 
        X_test.iloc[0],
        matplotlib=True,
        show=False
    )
    plt.tight_layout()
    plt.savefig("shap_force_plot.png", bbox_inches="tight")
    plt.close()
    print("Static force plot saved to shap_force_plot.png")
