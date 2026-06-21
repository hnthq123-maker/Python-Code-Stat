from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, brier_score_loss, roc_curve

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"; RES = ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

data = load_breast_cancer(as_frame=True)
X, y = data.data.copy(), data.target.copy()

models = {
    "Ridge logistic": (
        Pipeline([("scale", StandardScaler()),
                  ("model", LogisticRegression(penalty="l2", solver="liblinear", max_iter=3000))]),
        {"model__C":[0.1,1,10]}),
    "Lasso logistic": (
        Pipeline([("scale", StandardScaler()),
                  ("model", LogisticRegression(penalty="l1", solver="liblinear", max_iter=3000))]),
        {"model__C":[0.1,1,10]}),
    "RBF SVM": (
        Pipeline([("scale", StandardScaler()),
                  ("model", SVC(kernel="rbf", probability=True, random_state=42))]),
        {"model__C":[1,10], "model__gamma":["scale",0.01]}),
    "Random forest": (
        Pipeline([("model", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1))]),
        {"model__max_depth":[4,None], "model__min_samples_leaf":[1,3]})
}

outer = StratifiedKFold(3, shuffle=True, random_state=2026)
inner = StratifiedKFold(2, shuffle=True, random_state=2027)
rows=[]; oof={m:np.zeros(len(y)) for m in models}

for fold,(tr,te) in enumerate(outer.split(X,y),1):
    for name,(est,grid) in models.items():
        gs=GridSearchCV(est,grid,scoring="roc_auc",cv=inner,n_jobs=1,refit=True)
        gs.fit(X.iloc[tr],y.iloc[tr])
        prob=gs.predict_proba(X.iloc[te])[:,1]
        pred=(prob>=.5).astype(int)
        oof[name][te]=prob
        rows.append({"model":name,"fold":fold,
                     "roc_auc":roc_auc_score(y.iloc[te],prob),
                     "accuracy":accuracy_score(y.iloc[te],pred),
                     "log_loss":log_loss(y.iloc[te],prob),
                     "brier_score":brier_score_loss(y.iloc[te],prob),
                     "best_params":json.dumps(gs.best_params_)})

df=pd.DataFrame(rows)
summary=df.groupby("model")[["roc_auc","accuracy","log_loss","brier_score"]].agg(["mean","std"])
summary.columns=[f"{a}_{b}" for a,b in summary.columns]
summary=summary.sort_values(["roc_auc_mean","log_loss_mean"],ascending=[False,True])
df.to_csv(RES/"nested_cv_fold_results.csv",index=False)
summary.to_csv(RES/"nested_cv_summary.csv")
print(summary.round(4))
