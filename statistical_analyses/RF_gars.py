
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

# === Load Data ===
file_path = "_All_data_GARS_Completa_14_April_2025 (2).xlsx"
sheet_name = "all_data_plus_2024_sem_notacao_"
df = pd.read_excel(file_path, sheet_name=sheet_name)
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df['Ano'] = df['Date'].dt.year
df['Mes'] = df['Date'].dt.month
df['Season'] = df['Mes'].apply(lambda x: 'wet' if x in [1, 2, 3, 4, 12] else 'dry')

# === Clean and Convert Columns ===
cols = ['Bactérias totais', 'Vírus Totais', 'HNA.ml-1_SN', 'LNA.ml-1_SN',
        'Depth', 'Salinity', 'Ano', 'Bactérias Heterotróficas_SN']
for col in cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df['VMR'] = df['Vírus Totais'] / df['Bactérias totais']
df['HNA_LNA_ratio'] = df['HNA.ml-1_SN'] / df['LNA.ml-1_SN']
df['Total_active_bac'] = df['HNA.ml-1_SN'] + df['LNA.ml-1_SN']

# === 1. RF: Physicochemical Predictors Only ===
rf_phys = df.dropna(subset=['VMR', 'Salinity', 'Depth', 'Ano'])
X_phys = rf_phys[['Salinity', 'Depth', 'Ano']]
y_phys = rf_phys['VMR']
X_train, X_test, y_train, y_test = train_test_split(X_phys, y_phys, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
perm_phys = permutation_importance(rf_model, X_test_scaled, y_test, n_repeats=30, random_state=42)
print("\n=== RF: Physicochemical Predictors ===")
print(pd.DataFrame({'Feature': X_phys.columns,
                    'Importance Mean': perm_phys.importances_mean}).sort_values(by='Importance Mean', ascending=False))

# === 2. RF: Cytometry Predictors Only ===
rf_cyto = df.dropna(subset=['VMR', 'HNA.ml-1_SN', 'LNA.ml-1_SN'])
X_cyto = rf_cyto[['HNA.ml-1_SN', 'LNA.ml-1_SN']]
y_cyto = rf_cyto['VMR']
X_train, X_test, y_train, y_test = train_test_split(X_cyto, y_cyto, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
rf_model2 = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model2.fit(X_train_scaled, y_train)
perm_cyto = permutation_importance(rf_model2, X_test_scaled, y_test, n_repeats=30, random_state=42)
print("\n=== RF: Cytometry Predictors ===")
print(pd.DataFrame({'Feature': X_cyto.columns,
                    'Importance Mean': perm_cyto.importances_mean}).sort_values(by='Importance Mean', ascending=False))

# === 3. MLRs ===
df_model = df.dropna(subset=['VMR', 'HNA.ml-1_SN', 'LNA.ml-1_SN', 'Bactérias Heterotróficas_SN', 'Bactérias totais', 'Vírus Totais'])

# a) VMR ~ HNA + LNA
X1 = sm.add_constant(df_model[['HNA.ml-1_SN', 'LNA.ml-1_SN']])
y1 = df_model['VMR']
mlr1 = sm.OLS(y1, X1).fit()
print("\n=== MLR: VMR ~ HNA + LNA ===")
print(mlr1.summary())

# b) VMR ~ HNA_LNA_ratio
X2 = sm.add_constant(df_model[['HNA_LNA_ratio']])
mlr2 = sm.OLS(y1, X2).fit()
print("\n=== MLR: VMR ~ HNA:LNA ratio ===")
print(mlr2.summary())

# c) Virus Totais ~ Bac Het
X3 = sm.add_constant(df_model[['Bactérias Heterotróficas_SN']])
y3 = df_model['Vírus Totais']
mlr3 = sm.OLS(y3, X3).fit()
print("\n=== MLR: Virus ~ Bac Het ===")
print(mlr3.summary())

# d) Virus Totais ~ Bac Tot
X4 = sm.add_constant(df_model[['Bactérias totais']])
mlr4 = sm.OLS(y3, X4).fit()
print("\n=== MLR: Virus ~ Bac Tot ===")
print(mlr4.summary())

# === 4. Plot: VMR by Year and Salinity and Season ===
plt.figure(figsize=(10, 5))
sns.scatterplot(data=df_model, x='Ano', y='VMR', hue='Salinity', style='Season', palette='viridis', s=70)
plt.title('VMR by Year, Salinity, and Season')
plt.tight_layout()
plt.savefig("vmr_by_year_salinity_season.png")
