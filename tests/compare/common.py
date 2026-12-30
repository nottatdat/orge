"""Trains the same model with orge and XGBoost and compares trees, metrics and predictions."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, xgboost as xgb, subprocess, json, os, sys, re, tempfile
T=tempfile.mkdtemp(prefix='orge-compare-')+'/'
B=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),'.build','orge')
counts={'ok':0,'bad':0}
only=sys.argv[1] if len(sys.argv)>1 else ''
def files(pre,X,y,kw):
    a=[]
    np.save(T+pre+'x.npy',X.astype('f4')); a.append(f'{pre}data={T}{pre}x.npy')
    if y is not None: np.save(T+pre+'y.npy',y.astype('f4')); a.append(f'{pre}label={T}{pre}y.npy')
    for k,v in kw.items():
        if k=='feature_types': a.append(f'{pre}feature_types={",".join(v)}'); continue
        np.save(T+pre+k+'.npy',np.asarray(v).astype('f4')); a.append(f'{pre}{k}={T}{pre}{k}.npy')
    return a
def run(name,X,y,params,rounds=5,Xt=None,yt=None,meta={},metat={},extra=[],model=None,tol=1e-4,exact=True):
    if only and only not in name: return
    params={'seed':3,'nthread':4,**params}
    a=[B,'train',f'rounds={rounds}',f'model_out={T}m.json','eval_train=1','digits=17']+files('',X,y,meta)
    d=xgb.DMatrix(X.astype('f4'),label=y,**meta); evs=[(d,'train')]
    if model is not None: open(T+'in.json','wb').write(model.save_raw('json')); a.append(f'model={T}in.json')
    if Xt is not None: a+=files('eval.',Xt,yt,metat); dt=xgb.DMatrix(Xt.astype('f4'),label=yt,**metat); evs.append((dt,'test'))
    for k,v in params.items():
        for vv in (v if k=='eval_metric' and isinstance(v,list) else [v]): a.append(f'{k}={vv}')
    r=subprocess.run(a,capture_output=True,text=True)
    if r.returncode: counts['bad']+=1; print(name,'BAD orge failed:',r.stderr[-300:].strip()); return
    lines=[l for l in r.stdout.splitlines() if l.startswith('[')]
    b=xgb.Booster(params,cache=[d]) if model is None else model.copy()
    if model is not None: b.set_param(params)
    ref=[]
    start=b.num_boosted_rounds() if model is not None and params.get('process_type')!='update' else 0
    for i in range(rounds):
        b.update(d,start+i); ref.append(b.eval_set(evs,i))
    w=0;bad=''
    num=lambda l:[(re.split(r':(?=[^:]*$)',f)[0],float(f.rsplit(':',1)[1])) for f in l.split('\t')[1:]]
    for l,m in zip(lines,ref):
        for (n1,v1),(n2,v2) in zip(num(l),num(m)):
            if n1!=n2: bad+=f' name {n1}/{n2}'
            if np.isnan(v1)!=np.isnan(v2): bad+=f' nan {n1} {v1} {v2}'
            elif not np.isnan(v1): w=max(w,abs(v1-v2)/(1e-3+abs(v2)))
        if len(num(l))!=len(num(m)): bad+=' count'
    if w>tol: bad+=f' metric diff {w:.1e}'
    mine=json.load(open(T+'m.json'))['learner']; rj=json.loads(b.save_raw('json'))['learner']
    gm,gr=mine['gradient_booster'],rj['gradient_booster']
    if gr['name']=='gblinear':
        u,v=np.array(gm['model']['weights']),np.array(gr['model']['weights']); e=np.abs(u-v).max()
        if e>tol*max(1,np.abs(v).max()): bad+=f' weights {e:.1e}'
    else:
        gm=gm.get('gbtree',gm);gr=gr.get('gbtree',gr)
        mt,rt=gm['model']['trees'],gr['model']['trees']
        if len(mt)!=len(rt): bad+=' ntrees'
        if gm['model'].get('weight_drop')!=gr['model'].get('weight_drop'):
            u,v=gm['model'].get('weight_drop'),gr['model'].get('weight_drop')
            if u is None or v is None or not np.allclose(u,v,rtol=1e-6): bad+=f' weight_drop {str(u)[:60]} {str(v)[:60]}'
        first=None
        for i,(p,q) in enumerate(zip(mt,rt)):
            for k in ['left_children','right_children','parents','split_indices','split_type','categories','categories_nodes','default_left']:
                if p[k]!=q[k]: first=first or f' tree{i}.{k}'
            if p['tree_param']!=q['tree_param']: first=first or f' tree{i}.tree_param {p["tree_param"]} {q["tree_param"]}'
            for k in ['split_conditions','base_weights','sum_hessian','loss_changes','leaf_weights']:
                if len(p.get(k,[]))==len(q.get(k,[])):
                    u,v=np.array(p.get(k,[])),np.array(q.get(k,[]))
                    if len(u):
                        fin=np.isfinite(v)
                        m=np.max(np.abs(u-v)[fin]/(1e-6+np.abs(v[fin])+(np.abs(v[fin]).max()*1e-2)))
                        if m>tol: first=first or f' tree{i}.{k}:{m:.1e}'
                else: first=first or f' tree{i}.{k}:len'
        if first and exact: bad+=first
    try:
        b2=xgb.Booster(model_file=T+'m.json'); 
        e=np.abs(b2.predict(d,output_margin=True)-b.predict(d,output_margin=True)).max()
    except Exception as x: e=str(x)[:200]
    good=not bad and not isinstance(e,str) and e<=1e-4*max(1,np.abs(b.predict(d,output_margin=True)).max())
    # The other formats: orge writes UBJSON, orge reads both of XGBoost's files.
    if good and gr['name']!='gblinear':
        want=b.predict(d,output_margin=True).reshape(-1)
        for f in ('ref.json','ref.ubj'):
            b.save_model(T+f)
            q=subprocess.run([B,'predict','output=margin',f'model={T}{f}',f'out={T}p.npy']+[z for z in files('',X,None,{k:v for k,v in meta.items() if k in('feature_types','base_margin')})],capture_output=True,text=True)
            if q.returncode: good=False; bad+=' reading '+f+': '+q.stderr[-200:]
            elif np.abs(np.load(T+'p.npy').reshape(-1)-want).max()>1e-5*max(1,np.abs(want).max()): good=False; bad+=' predicting with '+f
    counts['ok' if good else 'bad']+=1
    print(f'{name:34s}','OK ' if good else 'BAD','metric',f'{w:.1e}','pred',e,bad)
    return b
def finish():
    print('ok',counts['ok'],'bad',counts['bad']); sys.exit(counts['bad']>0)
