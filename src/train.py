"""Reproducible full analysis. Run: python src/train.py
Raw data are never overwritten. Holdout outcomes are opened only after CV selection.
EDA is limited to the training partition. No feature selection based on test results.
"""
from pathlib import Path
import json, hashlib, platform, importlib.metadata, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve, average_precision_score)
from sklearn.dummy import DummyClassifier
from sklearn.base import clone
import joblib
from common import NUMERIC, CATEGORICAL, SEED, build_pipeline, baseline_models, search_spaces
from baseline import run_baselines
ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'; FIG=ROOT/'figures'; MOD=ROOT/'models'
for p in [RES,FIG,MOD]:p.mkdir(exist_ok=True)
sns.set_theme(style='whitegrid',font_scale=1.1)
plt.rcParams.update({'figure.dpi':130,'savefig.dpi':180,'axes.spines.top':False,'axes.spines.right':False})

def savefig(name):
    plt.tight_layout();plt.savefig(FIG/name,bbox_inches='tight');plt.close()
def jsonwrite(name, obj):
    (RES/name).write_text(json.dumps(obj,indent=2,default=lambda x: x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')
def wilson(successes,n):
    z=1.959963984540054;p=successes/n;den=1+z*z/n
    middle=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [middle-half,middle+half]
def score_vector(pipe,X):
    if hasattr(pipe,'decision_function'):return pipe.decision_function(X)
    return pipe.predict_proba(X)[:,1]
def evaluate(name,pipe,X,y):
    pred=pipe.predict(X);s=score_vector(pipe,X)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    row={'model':name,'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),
         'recall':recall_score(y,pred),'f1':f1_score(y,pred),'roc_auc':roc_auc_score(y,s),
         'average_precision':average_precision_score(y,s),'specificity':tn/(tn+fp),
         'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
    return row,pred,s

def main():
    df=pd.read_csv(ROOT/'data/Cleveland_hd.csv',na_values=['?'])
    assert df.shape==(303,14) and df['class'].notna().all()
    allowed={'sex':[0,1],'cp':[1,2,3,4],'fbs':[0,1],'restecg':[0,1,2],
             'exang':[0,1],'slope':[1,2,3],'ca':[0,1,2,3],'thal':[3,6,7]}
    for c,vals in allowed.items():assert df[c].dropna().isin(vals).all(),c
    assert df['class'].isin([0,1,2,3,4]).all()
    X=df.drop(columns='class'); y=(df['class']>0).astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    assert set(Xtr.index).isdisjoint(set(Xte.index))
    # Persist original zero-based source row ids so the split is independently auditable.
    pd.DataFrame({'source_row_id':df.index,'partition':['train' if i in Xtr.index else 'test' for i in df.index]}).to_csv(RES/'split_manifest.csv',index=False)
    integrity={'rows':len(df),'columns':df.shape[1],'predictors':13,'duplicates':int(df.duplicated().sum()),
        'missing':df.isna().sum().to_dict(),'rows_with_missing':int(df.isna().any(axis=1).sum()),
        'target_original':df['class'].value_counts().sort_index().to_dict(),
        'target_binary':y.value_counts().sort_index().to_dict(),
        'train_n':len(Xtr),'test_n':len(Xte),'train_classes':ytr.value_counts().sort_index().to_dict(),
        'test_classes':yte.value_counts().sort_index().to_dict(),
        'train_missing':Xtr.isna().sum().to_dict(),'test_missing':Xte.isna().sum().to_dict(),
        'raw_sha256':hashlib.sha256((ROOT/'data/Cleveland_hd.csv').read_bytes()).hexdigest()}
    jsonwrite('integrity.json',integrity)
    print('Structural validation and split complete',flush=True)
    Xtr.describe().T.to_csv(RES/'train_descriptive_statistics.csv')
    # Training-only EDA. Pearson coefficients on continuous fields, pairwise complete.
    plotdata=Xtr.copy();plotdata['disease_present']=ytr
    plt.figure(figsize=(5.8,3.6));ax=sns.countplot(x=ytr.map({0:'Absent (0)',1:'Present (1)'}),color='#3976a8');ax.set(xlabel='Recorded disease status',ylabel='Training records',title='Training target distribution');
    for cont in ax.containers:ax.bar_label(cont)
    savefig('01_target_distribution.png')
    corr=plotdata[NUMERIC+['disease_present']].corr()
    corr.to_csv(RES/'train_correlation_matrix.csv')
    plt.figure(figsize=(7.5,5.2));sns.heatmap(corr,vmin=-1,vmax=1,cmap='vlag',annot=True,fmt='.2f');plt.title('Training data: numerical correlations');savefig('02_correlation_heatmap.png')
    pairs=[]
    for i,a in enumerate(NUMERIC):
        for bb in NUMERIC[i+1:]:
            z=Xtr[[a,bb]].dropna(); r,p=pearsonr(z[a],z[bb]);pairs.append({'variable_1':a,'variable_2':bb,'n':len(z),'pearson_r':r,'p_value':p})
    pt=pd.DataFrame(pairs);m=len(pt);order=np.argsort(pt.p_value.values);ranked=pt.p_value.values[order]
    adjusted=np.minimum.accumulate((ranked*m/np.arange(1,m+1))[::-1])[::-1];q=np.empty(m);q[order]=np.minimum(adjusted,1);pt['bh_q_value']=q;pt.to_csv(RES/'pearson_tests.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(10,6))
    outliers={}
    for c,ax in zip(NUMERIC,axes.flat):
        sns.boxplot(data=plotdata,x='disease_present',y=c,ax=ax,color='#9dc7dc');ax.set_xlabel('Disease present (0/1)')
        q1,q3=Xtr[c].quantile([.25,.75]);iqr=q3-q1
        outliers[c]={'q1':q1,'q3':q3,'lower_fence':q1-1.5*iqr,'upper_fence':q3+1.5*iqr,'flagged':int(((Xtr[c]<q1-1.5*iqr)|(Xtr[c]>q3+1.5*iqr)).sum())}
    axes.flat[-1].axis('off');fig.suptitle('Training data: numerical distributions by target');savefig('03_boxplots.png');jsonwrite('outlier_audit.json',outliers)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for bb,ax in zip(['thalach','chol'],axes):
        sns.regplot(data=Xtr,x='age',y=bb,ci=None,scatter_kws={'alpha':.45,'s':22},line_kws={'color':'#a52c3a'},ax=ax)
    fig.suptitle('Training-only linear trend illustrations (not prediction models)');savefig('04_regression_plots.png')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5));sns.countplot(data=plotdata,x='cp',hue='disease_present',ax=axes[0]);sns.countplot(data=plotdata,x='sex',hue='disease_present',ax=axes[1]);axes[0].set_title('Chest pain codes');axes[1].set_title('Source sex codes');savefig('05_categorical_counts.png')
    print('Training-only EDA complete',flush=True)
    # Actual initial response, frozen before refinement: defaults under identical folds.
    baseline=run_baselines(Xtr,ytr);baseline.to_csv(RES/'baseline_cv.csv',index=False)
    print('BASELINE\n'+baseline.to_string(index=False),flush=True)
    cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    fitted={};cvrows=[]
    for name,estimator in baseline_models().items():
        grid=GridSearchCV(build_pipeline(estimator),search_spaces()[name],
            scoring={'f1':'f1','recall':'recall','accuracy':'accuracy'},refit='f1',cv=cv,n_jobs=1,return_train_score=False)
        grid.fit(Xtr,ytr);fitted[name]=grid.best_estimator_
        pd.DataFrame(grid.cv_results_).to_csv(RES/(name.lower().replace(' ','_')+'_grid.csv'),index=False)
        i=grid.best_index_
        cvrows.append({'model':name,'cv_f1':grid.best_score_,'cv_f1_sd':grid.cv_results_['std_test_f1'][i],
           'cv_recall':grid.cv_results_['mean_test_recall'][i],'cv_accuracy':grid.cv_results_['mean_test_accuracy'][i],
           'candidates':len(grid.cv_results_['params']),'best_params':grid.best_params_})
        print('Tuned',name,grid.best_score_,flush=True)
    cvtable=pd.DataFrame(cvrows)
    # Lock champion using training-CV scores before any holdout evaluation.
    champion=cvtable.sort_values(['cv_f1','cv_recall','model'],ascending=[False,False,True]).iloc[0]['model']
    cvtable.to_csv(RES/'cv_summary.csv',index=False)
    improvement=baseline.merge(cvtable.drop(columns='best_params'),on='model');improvement['delta_cv_f1']=improvement.cv_f1-improvement.baseline_cv_f1;improvement.to_csv(RES/'refinement_comparison.csv',index=False)
    # Deployment artifact remains trained on 242 records. Never refit on the holdout.
    joblib.dump(fitted[champion],MOD/'best_pipeline.joblib')
    prep=fitted[champion].named_steps['preprocess'];arr=prep.transform(Xtr);names=prep.get_feature_names_out()
    prepared=pd.DataFrame(arr,columns=names,index=Xtr.index)
    assert not prepared.isna().any().any()
    prepared.to_csv(ROOT/'data/train_preprocessed.csv',index_label='source_row_id')
    Xtr.head(8).to_csv(RES/'before_preprocessing_sample.csv',index_label='source_row_id')
    prepared.head(8).to_csv(RES/'after_preprocessing_sample.csv',index_label='source_row_id')
    jsonwrite('preprocessing.json',{'numeric':NUMERIC,'categorical':CATEGORICAL,'transformed_columns':list(names),
       'shape':list(arr.shape),'numeric_medians':prep.named_transformers_['numeric'].named_steps['imputer'].statistics_.tolist(),
       'numeric_means_before_scaling':prep.named_transformers_['numeric'].named_steps['scaler'].mean_.tolist(),
       'numeric_scales':prep.named_transformers_['numeric'].named_steps['scaler'].scale_.tolist(),
       'categorical_modes':prep.named_transformers_['categorical'].named_steps['imputer'].statistics_.tolist(),
       'all_missing_after':int(prepared.isna().sum().sum()),'rows_removed':0,'features_removed':0})
    # Open test outcomes only here, after model selection is fixed.
    result=[];predictions=pd.DataFrame({'source_row_id':Xte.index,'actual':yte.values});curves={}
    baseline_holdout=[]
    for name,pipe in fitted.items():
        row,pred,s=evaluate(name,pipe,Xte,yte);result.append(row);curves[name]=(pred,s)
        predictions[name+'_prediction']=pred;predictions[name+'_score']=s
        initial=build_pipeline(baseline_models()[name]).fit(Xtr,ytr)
        br,_,_=evaluate(name,initial,Xte,yte);baseline_holdout.append(br)
        joblib.dump(pipe,MOD/(name.lower().replace(' ','_')+'.joblib'))
    dummy=DummyClassifier(strategy='most_frequent').fit(Xtr,ytr)
    dr,_,_=evaluate('Majority baseline',dummy,Xte,yte);result.append(dr)
    result=pd.DataFrame(result);result.to_csv(RES/'test_metrics.csv',index=False)
    pd.DataFrame(baseline_holdout).to_csv(RES/'baseline_test_metrics.csv',index=False)
    predictions.to_csv(RES/'test_predictions.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for (name,(pred,s)),ax in zip(curves.items(),axes):
        sns.heatmap(confusion_matrix(yte,pred,labels=[0,1]),annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax,
            xticklabels=['Absent','Present'],yticklabels=['Absent','Present']);ax.set(title=name,xlabel='Predicted',ylabel='Actual')
    savefig('06_confusion_matrices.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,(pred,s) in curves.items():
        fpr,tpr,_=roc_curve(yte,s);precision,recall,_=precision_recall_curve(yte,s)
        axes[0].plot(fpr,tpr,label=f'{name} AUC={roc_auc_score(yte,s):.3f}')
        axes[1].plot(recall,precision,label=f'{name} AP={average_precision_score(yte,s):.3f}')
    axes[0].plot([0,1],[0,1],'k--',alpha=.5);axes[1].axhline(yte.mean(),ls='--',color='gray',label='Prevalence')
    axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Held-out ROC curves');axes[1].set(xlabel='Recall',ylabel='Precision',title='Held-out precision–recall curves')
    for ax in axes:ax.legend(fontsize=8)
    savefig('07_roc_pr_curves.png')
    plt.figure(figsize=(9,4.5));tidy=result.melt(id_vars='model',value_vars=['accuracy','precision','recall','f1'],var_name='metric',value_name='score');sns.barplot(data=tidy,x='model',y='score',hue='metric');plt.ylim(0,1.05);plt.xticks(rotation=12);plt.title('Held-out classification metrics (61 records)');savefig('08_model_comparison.png')
    plt.figure(figsize=(7,4));bc=improvement[['model','baseline_cv_f1','cv_f1']].melt(id_vars='model',var_name='version',value_name='F1');sns.barplot(data=bc,x='model',y='F1',hue='version');plt.ylim(0,1);plt.title('Training CV: default versus tuned pipelines');savefig('09_prompt_refinement_comparison.png')
    bestrow=result[result.model==champion].iloc[0].to_dict()
    intervals={'accuracy_wilson_95':wilson(bestrow['tn']+bestrow['tp'],len(yte)),
               'recall_wilson_95':wilson(bestrow['tp'],bestrow['tp']+bestrow['fn'])}
    metadata={'selected_model':champion,'selection_rule':'Highest mean training 5-fold CV F1; recall then model name break exact ties',
       'seed':SEED,'holdout_fraction':.2,'training_rows':len(Xtr),'test_rows':len(Xte),
       'test_used_for_selection':False,'refit_on_full_dataset':False,'metrics':bestrow,'intervals':intervals,
       'cv_results':cvrows,'feature_order':list(X.columns),'positive_class':'Source class > 0',
       'training_ranges':{c:[float(Xtr[c].min()),float(Xtr[c].max())] for c in NUMERIC},
       'category_codes':allowed,'prediction_threshold':'Estimator default: probability >= 0.5 for LR/RF; decision margin >= 0 for SVM',
       'limitations':['Single small historical cohort','No external validation','SVM margin is not a calibrated probability','Tuned CV scores are selection estimates, not unbiased generalisation estimates']}
    (MOD/'metadata.json').write_text(json.dumps(metadata,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')
    jsonwrite('run_summary.json',metadata)
    packages=['numpy','pandas','scipy','scikit-learn','matplotlib','seaborn','streamlit','joblib']
    versions={}
    for k in packages:
        try: versions[k]=importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError: pass
    jsonwrite('environment.json',{'python':platform.python_version(),'packages':versions})
    (ROOT/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items())+'\n',encoding='utf-8')
    print('CHAMPION',champion,flush=True);print(result.to_string(index=False),flush=True)
    print('All outputs generated; holdout has not been reused for tuning.',flush=True)

if __name__=='__main__':main()
