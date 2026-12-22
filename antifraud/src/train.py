import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from src.features import features


def fit(train,cal,kind):
    prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(),StandardScaler()),['amount','age','count','risk']),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['payment'])])
    estimator=LogisticRegression() if kind=='linear' else HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=2026)
    model=make_pipeline(prep,estimator).fit(features(train),train.y)
    return CalibratedClassifierCV(FrozenEstimator(model),method='sigmoid').fit(features(cal),cal.y)


def policy(scores,threshold,limit):
    flags=np.asarray(scores)>=threshold
    return flags & (np.cumsum(flags)<=limit)


def costs(y,a):
    y=np.asarray(y); a=np.asarray(a); return 8000*y*(~a)+150*(1-y)*a


def threshold(scores,y,limit):
    options=np.r_[np.inf,np.quantile(scores,np.linspace(.97,1,121))]
    return float(min(options,key=lambda t:costs(y,policy(scores,t,limit)).sum()))
