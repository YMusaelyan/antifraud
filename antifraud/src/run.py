import json,hashlib,time,platform,tracemalloc,pickle
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import brier_score_loss
from data.generate import generate
from src.features import features
from src.train import fit,policy,costs,threshold
from src.service import Service
from src.monitor import Rollback


def main():
    d=generate(); d.to_csv('data/orders.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    groups=[d[d.month==i] for i in range(5)]
    mature=lambda g,end:g[g.label_ready<=end]
    train=mature(groups[0],groups[1].event_time.min()); val=mature(groups[1],groups[2].event_time.min()); cal=val.iloc[:len(val)//2]; tune=val.iloc[len(val)//2:]; test=groups[2]; replay=groups[3]
    rows=[]; bundles={}; actions={}
    rule=lambda g:g['count'].to_numpy()*g.risk.to_numpy()
    for kind in ['rule','linear','boost']:
        model=None if kind=='rule' else fit(train,cal,kind)
        score=lambda g:rule(g) if model is None else model.predict_proba(features(g))[:,1]
        t=threshold(score(tune),tune.y,int(len(tune)*.015)); a=policy(score(test),t,3000); actions[kind]=a
        v=int(costs(tune.y,policy(score(tune),t,int(len(tune)*.015))).sum())
        rows.append(dict(model=kind,validation_cost=v,test_cost=int(costs(test.y,a).sum()),reviews=int(a.sum()),tp=int((a& (test.y==1)).sum()),fn=int((~a & (test.y==1)).sum()),fp=int((a & (test.y==0)).sum()),brier=None if model is None else brier_score_loss(test.y,score(test))))
        if model is not None: bundles[kind]=dict(model=model,threshold=t,version=kind+'-v1')
    chosen=min(rows[1:],key=lambda r:r['validation_cost'])['model']; b=bundles[chosen]; joblib.dump(b,'artifacts/model.joblib'); pd.DataFrame(rows).to_csv('reports/models.csv',index=False)
    delta=costs(test.y,actions[chosen])-costs(test.y,actions['rule']); block=pd.Series(delta).groupby(np.arange(len(test))//(200000//30)).sum().to_numpy(); rng=np.random.default_rng(2026); boot=rng.choice(block,(2000,len(block)),replace=True).sum(axis=1)
    slices=[]
    for name,mask in [('all',np.ones(len(test),bool)),('new',test.age<14),('wallet',test.payment=='wallet'),('high_risk',test.risk>.6)]:
        y=test.y.to_numpy()[mask]; a=actions[chosen][mask]; slices.append(dict(slice=name,n=len(y),positives=int(y.sum()),cost=int(costs(y,a).sum()),reviews=int(a.sum())))
    pd.DataFrame(slices).to_csv('reports/slices.csv',index=False)
    p=b['model'].predict_proba(features(test))[:,1]; pd.DataFrame(dict(p=p,y=test.y)).groupby(pd.cut(p,np.linspace(0,1,11)),observed=True).agg(n=('y','size'),pred=('p','mean'),actual=('y','mean')).to_csv('reports/calibration.csv')
    raw=[]; sample=replay.iloc[:100].to_dict('records')
    for opt in [False,True]:
        s=Service(b,opt)
        for r in sample[:10]:s.handle(r)
        for repeat in range(3):
            for r in sample:
                start=time.perf_counter_ns(); s.handle(r); raw.append(dict(optimized=opt,repeat=repeat,ms=(time.perf_counter_ns()-start)/1e6))
    df=pd.DataFrame(raw); df.to_csv('reports/latency_raw.csv',index=False); df.groupby('optimized').ms.agg(['median',lambda x:x.quantile(.95)]).to_csv('reports/latency.csv')
    scores=b['model'].predict_proba(features(replay))[:,1]; a=policy(scores,b['threshold'],3000)
    rb=Rollback(b,bundles['boost' if chosen=='linear' else 'linear']); journal=[dict(stage='shadow',n=1000),dict(stage='canary',fraction=.1)]
    for i in range(2):journal.append(dict(window=i,n=1000,errors=20,rollback=rb.observe(1000,20,10),active=rb.active['version']))
    pd.DataFrame(journal).to_csv('reports/incident.csv',index=False)
    newtrain=mature(groups[3],groups[4].event_time.min()); new=fit(newtrain.iloc[:len(newtrain)//2],newtrain.iloc[len(newtrain)//2:],chosen); newp=new.predict_proba(features(groups[4]))[:,1]; oldp=b['model'].predict_proba(features(groups[4]))[:,1]; newcost=int(costs(groups[4].y,policy(newp,b['threshold'],3000)).sum()); oldcost=int(costs(groups[4].y,policy(oldp,b['threshold'],3000)).sum())
    report=dict(chosen=chosen,train=len(train),excluded_train=len(groups[0])-len(train),excluded_val=len(groups[1])-len(val),test_n=len(test),test_positives=int(test.y.sum()),delta_ci=np.quantile(boot,[.025,.975]).tolist(),replay_reviews=int(a.sum()),replay_cost=int(costs(replay.y,a).sum()),risk_mean_before=float(test.risk.mean()),risk_mean_after=float(groups[4].risk.mean()),retrain=dict(old_cost=oldcost,new_cost=newcost,decision='retain: candidate service gate not measured'),machine=platform.platform(),data_sha256=hashlib.sha256(Path('data/orders.csv.gz').read_bytes()).hexdigest(),code_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path('src').glob('*.py')))).hexdigest())
    Path('reports/summary.json').write_text(json.dumps(report,indent=2)); print(report)
if __name__=='__main__':main()
