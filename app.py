"""Educational Streamlit application. Run: streamlit run app.py
Loads the persisted training-only pipeline; does not train or collect patient records.
"""
from pathlib import Path
import json
import pandas as pd
import joblib
import streamlit as st
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Cleveland Heart Disease Coursework',layout='wide')
st.title('Heart Disease Prediction')
st.caption('COMP 30044 · Cleveland dataset · Educational demonstration')
st.info('Classifies the recorded disease-status label in a historical dataset. This is not a clinical diagnosis or a forecast of a future cardiac event.')

@st.cache_resource
def load_assets():
    return joblib.load(ROOT/'models/best_pipeline.joblib'),json.loads((ROOT/'models/metadata.json').read_text())

if not (ROOT/'models/best_pipeline.joblib').exists():
    st.error('Run python src/train.py before starting this app.');st.stop()
model,meta=load_assets()
st.write('Model selected using training cross-validation: **'+meta['selected_model']+'**')
labels={
    'sex':{0:'Female (source code 0)',1:'Male (source code 1)'},
    'cp':{1:'Typical angina',2:'Atypical angina',3:'Non-anginal pain',4:'Asymptomatic'},
    'fbs':{0:'At most 120 mg/dL',1:'Above 120 mg/dL'},
    'restecg':{0:'Normal',1:'ST-T wave abnormality',2:'Probable/definite LV hypertrophy'},
    'exang':{0:'No',1:'Yes'},'slope':{1:'Upsloping',2:'Flat',3:'Downsloping'},
    'ca':{0:'0 vessels',1:'1 vessel',2:'2 vessels',3:'3 vessels'},
    'thal':{3:'Normal',6:'Fixed defect',7:'Reversible defect'},
}
titles={'sex':'Sex (source definition)','cp':'Chest pain type','fbs':'Fasting blood sugar','restecg':'Resting ECG result','exang':'Exercise-induced angina','slope':'Peak exercise ST slope','ca':'Major vessels (fluoroscopy)','thal':'Thallium test result'}
with st.form('prediction_form'):
    a,b,c=st.columns(3)
    with a:
        age=st.number_input('Age (years)',min_value=18,max_value=100,value=63)
        bp=st.number_input('Resting blood pressure (mm Hg)',min_value=50,max_value=300,value=145)
        chol=st.number_input('Serum cholesterol (mg/dL)',min_value=50,max_value=800,value=233)
        hr=st.number_input('Maximum heart rate (beats/min)',min_value=30,max_value=250,value=150)
        oldpeak=st.number_input('ST depression relative to rest (oldpeak)',min_value=0.0,max_value=10.0,value=2.3,step=.1)
    cat={}
    for i,(key,choices) in enumerate(labels.items()):
        with [b,c][i%2]:
            cat[key]=st.selectbox(titles[key],list(choices),format_func=lambda v,k=key:labels[k][v])
    submit=st.form_submit_button('Predict recorded disease status')

def show_prediction(row):
    frame=pd.DataFrame([row])[meta['feature_order']]
    pred=int(model.predict(frame)[0])
    st.subheader('Model output')
    st.write('**Predicted label: '+('Disease present (1)' if pred else 'Disease absent (0)')+'**')
    if hasattr(model,'predict_proba'):
        st.metric('Model score for disease present',f'{model.predict_proba(frame)[0,1]:.3f}')
        st.caption('This model score is not a clinically calibrated personal risk estimate.')
    else:
        st.metric('Decision margin',f'{float(model.decision_function(frame)[0]):.3f}')
        st.caption('Positive margin indicates class 1. A decision margin is not a probability.')
    outside=[k for k,(lo,hi) in meta['training_ranges'].items() if not lo<=row[k]<=hi]
    if outside:st.warning('Outside the observed training range: '+', '.join(outside)+'. Predictions may be unreliable.')
    st.dataframe(frame,hide_index=True)

if submit:
    show_prediction({'age':age,'trestbps':bp,'chol':chol,'thalach':hr,'oldpeak':oldpeak,**cat})
if st.query_params.get('demo')=='1' and not submit:
    # Use a complete observed training record for screenshot demonstration only.
    source=pd.read_csv(ROOT/'data/Cleveland_hd.csv')
    manifest=pd.read_csv(ROOT/'results/split_manifest.csv')
    ids=manifest.loc[manifest.partition=='train','source_row_id']
    demo=source.loc[ids].dropna().drop(columns='class').iloc[0].to_dict()
    st.caption('Demonstration below uses one complete, observed training record. It is not an unseen validation result.')
    show_prediction(demo)
st.subheader('Held-out experiment results')
st.dataframe(pd.read_csv(ROOT/'results/test_metrics.csv').round(3),hide_index=True)
st.caption('One stratified holdout; 61 records. Model selection used training data only. External clinical validation has not been performed.')
