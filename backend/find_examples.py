import sys
import pandas as pd
from pathlib import Path

backend_dir = Path(r"c:\Users\prade\Downloads\sleepwell-ai-buddy-main\sleepwell-app\backend")
sys.path.insert(0, str(backend_dir / 'app'))

from preprocessor import SleepAssessmentInput, preprocess_input
from dsern_model import DSERNEnsemble

model_dir = backend_dir / "app" / "model_artifacts"
ensemble = DSERNEnsemble(model_dir)

df = pd.read_csv(r'c:\Users\prade\Downloads\sleepwell-ai-buddy-main\DSERN_SleepDisorder-20260304T032132Z-3-001\DSERN_SleepDisorder\data\Sleep_health_and_lifestyle_dataset.csv')
df['Sleep Disorder'] = df['Sleep Disorder'].fillna('None')

found = {'None': False, 'Insomnia': False, 'Sleep Apnea': False}
examples = {}

for _, row in df.iterrows():
    if all(found.values()):
        break
        
    true_label = row['Sleep Disorder']
    if found[true_label]:
        continue
        
    bmi = row['BMI Category']
    if bmi == 'Normal Weight':
        bmi = 'Normal'
        
    inp = SleepAssessmentInput(
        gender=row['Gender'],
        age=row['Age'],
        occupation=row['Occupation'],
        sleep_duration=row['Sleep Duration'],
        quality_of_sleep=row['Quality of Sleep'],
        physical_activity_level=row['Physical Activity Level'],
        stress_level=row['Stress Level'],
        bmi_category=bmi,
        heart_rate=row['Heart Rate'],
        daily_steps=row['Daily Steps'],
        blood_pressure=row['Blood Pressure']
    )
    
    features = preprocess_input(inp)
    pred, probs, conf = ensemble.predict(features)
    
    if pred == true_label:
        found[true_label] = True
        examples[true_label] = inp.dict()
        examples[true_label]['_confidence'] = conf

for k, v in examples.items():
    print(f"--- {k} ---")
    for fk, fv in v.items():
        print(f"{fk}: {fv}")
    print()
