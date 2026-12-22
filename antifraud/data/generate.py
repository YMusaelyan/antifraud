import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq


def generate(n=200000, months=5):
    rng = np.random.default_rng(2026)
    size=n*months
    t=pd.Timestamp('2026-01-01')+pd.to_timedelta(np.arange(size)*30*86400/n,unit='s')
    risk=rng.beta(2,5,size); count=rng.poisson(2,size)
    age=rng.exponential(180,size); amount=rng.lognormal(8,0.8,size)
    payment=rng.choice(['card','wallet','cash'],size)
    risk[-n:]=rng.beta(3,4,n)
    z=1.1*count*risk+2*risk+0.8*(age<14)+0.3*(payment=='wallet')+0.00003*amount
    intercept=brentq(lambda b:expit(z[:n]+b).mean()-.005,-30,0)
    return pd.DataFrame(dict(order_id=np.arange(size),user_id=rng.integers(0,50000,size),event_time=t,ingested_at=t,label_ready=t+pd.Timedelta(days=7),amount=amount,age=age,payment=payment,count=count,risk=risk,y=rng.binomial(1,expit(z+intercept)),month=np.arange(size)//n))
