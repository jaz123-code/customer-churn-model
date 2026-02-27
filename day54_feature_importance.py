import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from day50_tree_models import rf, X_train, y_train

#get feature importance 
importances= rf.feature_importances_


#get feature names
feature_names=X_train.columns

#create dataframe
importance_df=pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

#sort by importance
importance_df=importance_df.sort_values(by="Importance", ascending=False)

print(importance_df.head(10))

plt.figure(figsize=(10,6))
plt.barh(importance_df["Feature"][:10], importance_df["Importance"][:10])
plt.gca().invert_yaxis()
plt.xlabel("Importance score")
plt.title("Top 10 Feature Importances")
plt.show()