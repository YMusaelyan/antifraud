import pandas as pd
import numpy as np
from src.features import history
from src.train import policy,costs
from src.service import Budget
from src.monitor import Rollback
from data.generate import generate

def test_late():
    t=pd.Timestamp('2026-01-01 10:00'); d=pd.DataFrame({'event_time':[t,t],'ingested_at':[t,t+pd.Timedelta(seconds=1)]}); assert len(history(d,t))==1

def test_budget():
    assert policy([.9,.8,.7],.5,2).tolist()==[True,True,False]
    b=Budget(1); assert b.decide(True) and not b.decide(True)

def test_cost():
    assert costs([1,0],np.array([False,True])).sum()==8150

def test_rollback():
    r=Rollback({'version':'v1'},{'version':'v2'}); assert not r.observe(1000,20,1); assert r.observe(1000,20,1); assert r.active['version']=='v1'

def test_generator():
    d=generate(100,5); assert len(d)==500; assert (d.label_ready-d.event_time==pd.Timedelta(days=7)).all()
