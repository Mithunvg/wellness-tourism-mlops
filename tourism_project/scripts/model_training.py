import os, joblib, numpy as np, mlflow, mlflow.sklearn
from datasets import load_dataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               AdaBoostClassifier, BaggingClassifier)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from huggingface_hub import HfApi, login

HF_TOKEN     = os.environ["HF_TOKEN"]
HF_USERNAME  = os.environ.get("HF_USERNAME", "YOUR_HF_USERNAME")
DATASET_REPO = f"{HF_USERNAME}/wellness-tourism-dataset"
MODEL_REPO   = f"{HF_USERNAME}/wellness-tourism-model"

login(token=HF_TOKEN)
api = HfApi()

tr = load_dataset(DATASET_REPO, data_files="train.csv", split="train").to_pandas()
te = load_dataset(DATASET_REPO, data_files="test.csv",  split="train").to_pandas()
X_train, y_train = tr.drop("ProdTaken", axis=1), tr["ProdTaken"]
X_test,  y_test  = te.drop("ProdTaken", axis=1), te["ProdTaken"]

scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
X_te_sc = scaler.transform(X_test)

sm = SMOTE(random_state=42)
X_tr_res, y_tr_res = sm.fit_resample(X_tr_sc, y_train)

mlflow.set_experiment("WellnessTourism_Prediction")
configs = {
    "XGBoost":          (XGBClassifier(random_state=42, eval_metric="logloss", use_label_encoder=False, n_jobs=-1),
                         {"n_estimators":[100,200],"learning_rate":[0.05,0.1],"max_depth":[3,6]}),
    "GradientBoosting": (GradientBoostingClassifier(random_state=42),
                         {"n_estimators":[100,200],"learning_rate":[0.05,0.1],"max_depth":[3,5]}),
    "RandomForest":     (RandomForestClassifier(random_state=42, n_jobs=-1),
                         {"n_estimators":[100,200],"max_depth":[6,10]}),
    "Bagging":          (BaggingClassifier(random_state=42, n_jobs=-1),
                         {"n_estimators":[50,100],"max_samples":[0.7,1.0]}),
    "AdaBoost":         (AdaBoostClassifier(random_state=42),
                         {"n_estimators":[50,100],"learning_rate":[0.1,0.5]}),
}

best_f1, best_name, best_model, best_params = 0, None, None, {}
for name, (model, params) in configs.items():
    gs = GridSearchCV(model, params, cv=5, scoring="f1", n_jobs=-1)
    gs.fit(X_tr_res, y_tr_res)
    est  = gs.best_estimator_
    yp   = est.predict(X_te_sc)
    ypr  = est.predict_proba(X_te_sc)[:,1]
    f1   = f1_score(y_test, yp)
    auc  = roc_auc_score(y_test, ypr)
    acc  = accuracy_score(y_test, yp)
    with mlflow.start_run(run_name=name):
        mlflow.log_params(gs.best_params_)
        mlflow.log_metrics({"f1":f1,"roc_auc":auc,"accuracy":acc})
        mlflow.sklearn.log_model(est, "model")
    if f1 > best_f1:
        best_f1, best_name, best_model, best_params = f1, name, est, gs.best_params_

print(f"Best: {best_name}  F1={best_f1:.4f}")
os.makedirs("tourism_project/model_building", exist_ok=True)
joblib.dump(best_model, "tourism_project/model_building/best_model.pkl")
joblib.dump(scaler,     "tourism_project/model_building/scaler.pkl")
api.create_repo(repo_id=MODEL_REPO, repo_type="model", exist_ok=True)
for fname in ["best_model.pkl", "scaler.pkl"]:
    api.upload_file(
        path_or_fileobj=f"tourism_project/model_building/{fname}",
        path_in_repo=fname, repo_id=MODEL_REPO, repo_type="model"
    )
print("Model and scaler registered on HF Model Hub.")
