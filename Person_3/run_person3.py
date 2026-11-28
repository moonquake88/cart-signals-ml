from pathlib import Path
import sys,time,json,platform,hashlib,warnings
import numpy as np,pandas as pd,sklearn,joblib
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV,cross_validate,cross_val_predict
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from preprocessing import load_training,make_preprocessor,SEED
OUT=ROOT/'results'; OUT.mkdir(parents=True,exist_ok=True)
X,y,cv=load_training()
pipe=Pipeline([('prep',make_preprocessor(model='forest',spec='primary')),('model',RandomForestClassifier(n_estimators=300,max_features='sqrt',random_state=SEED,n_jobs=1))])
grid={'model__max_depth':[6,12,None],'model__min_samples_leaf':[5,20,50]}
start=time.perf_counter()
s=GridSearchCV(pipe,grid,scoring={'AP':'average_precision','ROC_AUC':'roc_auc','Brier':'neg_brier_score'},refit='AP',cv=cv,n_jobs=4,return_train_score=False,error_score='raise')
s.fit(X,y)
elapsed=time.perf_counter()-start
r=pd.DataFrame(s.cv_results_);r.to_csv(OUT/'rf_grid_cv.csv',index=False)
best=s.best_index_; folds=[]
for k,(tr,va) in enumerate(cv):
 folds.append({'model':'Random forest','fold':k+1,'n_fit':len(tr),'n_valid':len(va),'n_positive_valid':int(y.iloc[va].sum()),'AP':r.loc[best,f'split{k}_test_AP'],'ROC_AUC':r.loc[best,f'split{k}_test_ROC_AUC'],'Brier':-r.loc[best,f'split{k}_test_Brier']})
baseline=cross_validate(DummyClassifier(strategy='prior'),np.zeros((len(y),1)),y,cv=cv,scoring={'AP':'average_precision','ROC_AUC':'roc_auc','Brier':'neg_brier_score'},n_jobs=1)
for k,(tr,va) in enumerate(cv): folds.append({'model':'Baseline','fold':k+1,'n_fit':len(tr),'n_valid':len(va),'n_positive_valid':int(y.iloc[va].sum()),'AP':baseline['test_AP'][k],'ROC_AUC':baseline['test_ROC_AUC'][k],'Brier':-baseline['test_Brier'][k]})
pd.DataFrame(folds).to_csv(OUT/'cv_fold_metrics.csv',index=False)
summary=[]
for model in ['Baseline','Random forest']:
 f=pd.DataFrame(folds).query('model == @model');rf=model=='Random forest'
 summary.append({'model':model,'status':'computed','CV_AP_mean':f.AP.mean(),'CV_AP_SD':f.AP.std(ddof=0),'CV_ROC_AUC_mean':f.ROC_AUC.mean(),'CV_Brier_mean':f.Brier.mean(),'mean_fit_seconds':r.loc[best,'mean_fit_time'] if rf else baseline['fit_time'].mean(),'mean_score_seconds':r.loc[best,'mean_score_time'] if rf else baseline['score_time'].mean()})
for model in ['Logistic','Ridge','Lasso','Screened Ridge']:summary.append({'model':model,'status':'pending Person 2'})
pd.DataFrame(summary).to_csv(OUT/'model_comparison_cv.csv',index=False)
joblib.dump(s.best_estimator_,OUT/'rf_primary.joblib',compress=3)
pred=cross_val_predict(s.best_estimator_,X,y,cv=cv,method='predict_proba',n_jobs=4)[:,1]
pd.DataFrame({'session_id':X.index,'cv_fold':[next(k+1 for k,(_,va) in enumerate(cv) if i in va) for i in range(len(X))],'y':y.to_numpy(),'rf_oof_probability':pred}).to_csv(OUT/'rf_oof_predictions.csv',index=False)
meta={'seed':SEED,'spec':'primary','excluded':['PageValues'],'n_train':len(X),'n_positive':int(y.sum()),'n_folds':5,'n_candidates':len(r),'n_cv_fits':len(r)*5,'best_params':s.best_params_,'fixed_params':{'n_estimators':300,'max_features':'sqrt','class_weight':None,'random_state':SEED,'n_jobs':1},'best_CV_AP':s.best_score_,'best_CV_AP_SD':r.loc[best,'std_test_AP'],'best_mean_fit_seconds':r.loc[best,'mean_fit_time'],'refit_seconds':s.refit_time_,'grid_wall_seconds':elapsed,'parallel_candidates':4,'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__,'platform':platform.platform(),'machine':platform.machine(),'manifest_sha256':hashlib.sha256((ROOT/'data/split_manifest.csv').read_bytes()).hexdigest(),'test_evaluated':False,'selection_caveat':'Best CV score reuses tuning folds and is selection-optimistic; not a nested-CV estimate or final test conclusion.'}
(OUT/'run_metadata.json').write_text(json.dumps(meta,indent=2))
print(json.dumps(meta,indent=2));print(pd.DataFrame(summary).to_string(index=False))
