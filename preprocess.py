import numpy as np
import pandas as pd

columns = [f"feature_{i:02d}" for i in range(50)]

df = pd.read_csv("X_test.csv")
df = df[columns].replace([np.inf, -np.inf], np.nan)
df.to_csv("X_test_preprocessed.csv", index=False)