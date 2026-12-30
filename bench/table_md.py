"""table_md.py RESULTS.jsonl > part of BENCHMARKS.md. Fastest time and best score of each row are bold; equal at the printed precision counts as best."""
import json,sys
D={}
for l in open(sys.argv[1]):
    r=json.loads(l);D.setdefault(r['data'],{})[r['lib']]=r
L=[('orge','orge'),('orge-255','orge, `max_categories=255`'),('orge-ctr','orge, symmetric trees'),('xgboost','XGBoost'),('lightgbm','LightGBM'),('catboost','CatBoost')]
G=[('ROC AUC, higher is better','auc',['adult','amazon','kick','appetency','churn','upselling','higgs1m','higgs','epsilon','letters','covertype'],1),('NDCG@10, higher is better','ndcg10',['mslr','mq2008'],1),('RMSE, lower is better','rmse',['abalone','california'],-1)]
def sec(x):return f'{x:.2f}' if x<10 else f'{x:.1f}' if x<100 else f'{x:.0f}'
print('| Dataset | '+' | '.join(n for _,n in L)+' |\n|---|'+'---:|'*len(L))
runs={}
for title,m,sets,sign in G:
    print(f'| *{title}* |'+' |'*len(L))
    for d in sets:
        if d not in D:sys.exit('missing: '+d)
        R=D[d];sc={l:f"{r['score'][m]:.4f}" for l,r in R.items()};t={l:sec(r['seconds']) for l,r in R.items()}
        best=max(sc.values(),key=lambda v:sign*float(v));fast=min(t.values(),key=float);runs.setdefault(min(len(r['all']) for r in R.values()),[]).append(d)
        b=lambda v,w:f'**{v}**' if v==w else v
        print(f'| {d} | '+' | '.join(f"{b(t[l],fast)} s · {b(sc[l],best)}" if l in R else '–' for l,_ in L)+' |')
print('\nRuns per time: '+'; '.join(f"{n}: {', '.join(v)}" for n,v in sorted(runs.items(),reverse=True))+'.')
