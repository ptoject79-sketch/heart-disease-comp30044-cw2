"""Shared, leakage-safe preprocessing for the Kaggle Cleveland dataset."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

NUMERIC = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
CATEGORICAL = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
FEATURES = NUMERIC + CATEGORICAL
SEED = 42

def build_pipeline(model):
    numeric = Pipeline([('imputer', SimpleImputer(strategy='median')),
                        ('scaler', StandardScaler())])
    categorical = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    preparation = ColumnTransformer([('numeric', numeric, NUMERIC),
                                    ('categorical', categorical, CATEGORICAL)])
    return Pipeline([('preprocess', preparation), ('model', model)])

def baseline_models():
    return {
        'Logistic Regression': LogisticRegression(max_iter=3000, random_state=SEED),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
        'SVM': SVC(random_state=SEED),
    }

def search_spaces():
    return {
        'Logistic Regression': {'model__C': [0.01, 0.1, 1, 10],
                                'model__class_weight': [None, 'balanced']},
        'Random Forest': {'model__max_depth': [None, 4, 8],
                          'model__min_samples_leaf': [1, 3],
                          'model__class_weight': [None, 'balanced']},
        'SVM': [ {'model__kernel': ['rbf'], 'model__C': [0.1, 1, 10],
                  'model__gamma': ['scale', 0.01, 0.1],
                  'model__class_weight': [None, 'balanced']},
                 {'model__kernel': ['linear'], 'model__C': [0.1, 1, 10],
                  'model__class_weight': [None, 'balanced']}],
    }
