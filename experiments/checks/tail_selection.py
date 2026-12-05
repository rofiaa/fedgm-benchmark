"""Does the outcome LASSO drop heavy-tailed covariates (heavy-tailed ACIC, src/dgps/heavytail.py)?
And is matching on all covariates better there? No search, equal weights or LASSO weights.

    python -m experiments.checks.tail_selection   # -> results/checks/tail_selection.csv (1 min)
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from src.dgps import heavytail
from src.estimators import fedgm_select
KW=dict(prognostic=False,empty="all",sigma="pooled_diag",smd_den="pooled",m=4,reuse=None,ba_models=("binned_t",),target="ATT")
def one(a):
    alpha,seed=a
    df=heavytail.generate(seed,alpha); t=df.attrs["tau_true"]; o={"alpha":str(alpha),"seed":seed}
    s=fedgm_select.estimate_multi(df,["FedMaha","FedLW"],select="outcome",rule="1se",lasso_weights=True,seed=seed,**KW)
    r=s["FedMaha"]
    o["sel"]=";".join(r["selected"])
    for k in heavytail.TAIL: o["has_"+k]=k in r["selected"]
    o["selected, equal"]=s["FedMaha-BA@binned_t"]["tau"]-t; o["selected, LASSO weights"]=s["FedLW-BA@binned_t"]["tau"]-t
    o["n"]=r.get("n_selected")
    a=fedgm_select.estimate_multi(df,["FedMaha"],select="none",seed=seed,**KW)
    o["all, equal"]=a["FedMaha-BA@binned_t"]["tau"]-t
    return o
if __name__=="__main__":
    jobs=[(a,r) for a in (None,3,2,1.5) for r in range(100)]
    with Pool(7) as p: d=pd.DataFrame(p.map(one,jobs,chunksize=4))
    d.to_csv("results/checks/tail_selection.csv",index=False)
    e=[c for c in d if "," in c]; h=[c for c in d if c.startswith("has_")]
    print(d.groupby("alpha")[h+["n"]].mean().round(2).to_string())
    print((d.set_index("alpha")[e]**2).groupby(level=0).mean().pow(.5).round(3).to_string())
    z=lambda v: v.mean()/(v.std(ddof=1)/len(v)**.5)
    print({a:round(z(g["all, equal"]**2-g["selected, equal"]**2),1) for a,g in d.groupby("alpha")}, "z all vs selected, <0 = all better")
