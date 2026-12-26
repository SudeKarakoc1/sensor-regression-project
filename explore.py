import pandas as pd

X = pd.read_csv("X_train.csv")
y = pd.read_csv("y_train.csv")["target"]

print(X.shape, y.shape)
print(X.describe().T)          # sütunların ölçekleri
print(X.corrwith(y).sort_values(key=abs, ascending=False).head(15))

corr = X.corr().abs()          # birbirinin kopyası gibi olan sütunlar
for i, a in enumerate(corr.columns):
    for b in corr.columns[i+1:]:
        if corr.loc[a, b] > 0.95:
            print(a, b, round(corr.loc[a, b], 3))