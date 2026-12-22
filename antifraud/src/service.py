import time
import pandas as pd
from src.features import FIELDS

class Budget:
    def __init__(self,limit=3000):
        self.limit=limit; self.used=0
    def decide(self,flag):
        if flag and self.used<self.limit:
            self.used+=1; return True
        return False

class Service:
    def __init__(self,bundle,optimized=True):
        self.bundle=bundle; self.optimized=optimized; self.budget=Budget()
    def predict(self,row):
        if self.optimized:
            x=pd.DataFrame([[row[k] for k in FIELDS]],columns=FIELDS)
        else:
            x=pd.DataFrame([dict(row)])[FIELDS].copy()
        return float(self.bundle['model'].predict_proba(x)[0,1])
    def handle(self,row):
        reason='score'; score=None
        try:
            if row.get('timeout'): raise TimeoutError()
            score=self.predict(row); flag=score>=self.bundle['threshold']
        except (KeyError,ValueError,TypeError,TimeoutError):
            reason='degraded'; flag=True
        review=self.budget.decide(flag)
        if flag and not review: reason='budget_exhausted'
        return dict(version=self.bundle['version'],score=score,review=review,reason=reason)
