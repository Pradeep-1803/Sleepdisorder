import pandas as pd
import json
import numpy as np

# Load data
df_raw = pd.read_csv(r'c:\Users\prade\Downloads\sleepwell-ai-buddy-main\DSERN_SleepDisorder-20260304T032132Z-3-001\DSERN_SleepDisorder\data\Sleep_health_and_lifestyle_dataset.csv')
df_pre = pd.read_csv(r'c:\Users\prade\Downloads\sleepwell-ai-buddy-main\DSERN_SleepDisorder-20260304T032132Z-3-001\DSERN_SleepDisorder\data\preprocessed.csv')
meta = json.load(open(r'c:\Users\prade\Downloads\sleepwell-ai-buddy-main\DSERN_SleepDisorder-20260304T032132Z-3-001\DSERN_SleepDisorder\data\metadata.json'))

mean = meta['scaler_mean']
scale = meta['scaler_scale']
names = meta['feature_names']

# Indices
g_idx = names.index('Gender')
o_idx = names.index('Occupation')
b_idx = names.index('BMI Category')

# Recover pre-scaled values
pre_scaled_gender = df_pre['Gender'] * scale[g_idx] + mean[g_idx]
pre_scaled_occ = df_pre['Occupation'] * scale[o_idx] + mean[o_idx]
pre_scaled_bmi = df_pre['BMI Category'] * scale[b_idx] + mean[b_idx]

# Map mappings
res_o = pd.DataFrame({'Raw': df_raw['Occupation'], 'Encoded': pre_scaled_occ.round(5)})
print("Occupation Encoding:")
print(res_o.drop_duplicates().sort_values('Encoded').to_string(index=False))

res_b = pd.DataFrame({'Raw': df_raw['BMI Category'], 'Encoded': pre_scaled_bmi.round(5)})
print("\nBMI Encoding:")
print(res_b.drop_duplicates().sort_values('Encoded').to_string(index=False))

res_g = pd.DataFrame({'Raw': df_raw['Gender'], 'Encoded': pre_scaled_gender.round(5)})
print("\nGender Encoding:")
print(res_g.drop_duplicates().sort_values('Encoded').to_string(index=False))
