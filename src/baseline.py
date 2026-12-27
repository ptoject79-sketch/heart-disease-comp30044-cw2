"""Initial AI-assisted model implementation: untuned, training-only CV.
Run from project root: python src/baseline.py
No test outcomes are opened here. train.py invokes the same function.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from common import build_pipeline, baseline_models, SEED

def run_baselines(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows=[]
    for name, model in baseline_models().items():
        scores = cross_validate(build_pipeline(model), X_train, y_train, cv=cv,
                                scoring={'f1':'f1', 'recall':'recall', 'accuracy':'accuracy'},
                                n_jobs=1)
        rows.append({'model':name, 'baseline_cv_f1':scores['test_f1'].mean(),
                     'baseline_cv_recall':scores['test_recall'].mean(),
                     'baseline_cv_accuracy':scores['test_accuracy'].mean()})
    return pd.DataFrame(rows)

if __name__ == '__main__':
    root=Path(__file__).resolve().parents[1]
    df=pd.read_csv(root/'data/Cleveland_hd.csv',na_values=['?'])
    X=df.drop(columns='class'); y=(df['class']>0).astype(int)
    X_train, _, y_train, _=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
    result=run_baselines(X_train,y_train)
    (root/'results').mkdir(exist_ok=True)
    result.to_csv(root/'results/baseline_cv.csv',index=False)
    print(result.to_string(index=False))
