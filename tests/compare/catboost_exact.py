"""Compares symmetric trees and target statistics with CatBoost where both are deterministic: rows in their given order,
no sampling, no random strength. Run with an optional filter: `catboost_exact.py [part of a case name]`."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, catboost as cb, subprocess, json, os, sys, tempfile
T=tempfile.mkdtemp(prefix='orge-catboost-')+'/'
B=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),'.build','orge')
only=sys.argv[1] if len(sys.argv)>1 else ''
counts={'ok':0,'bad':0}
OBJ={'Logloss':'binary:logistic','CrossEntropy':'binary:logistic','RMSE':'reg:squarederror','MultiClass':'multi:softprob','Poisson':'count:poisson'}
def pool(X,y,cats,**kw):
    if not len(cats): return cb.Pool(X.astype('f4'),y,**kw)
    import pandas as pd
    return cb.Pool(pd.DataFrame({i:(['nan' if np.isnan(v) else str(int(v)) for v in X[:,i]] if i in cats else X[:,i].astype('f4')) for i in range(X.shape[1])}),y,cat_features=list(cats),**kw)
def train(X,y,Xt,cats,ours,rounds,meta):
    np.save(T+'x.npy',X.astype('f4')); np.save(T+'y.npy',y.astype('f4')); np.save(T+'xt.npy',Xt.astype('f4'))
    a=[B,'train',f'rounds={rounds}',f'data={T}x.npy',f'label={T}y.npy',f'model_out={T}m.orge','grow_policy=symmetric','nthread=4']
    a.append('feature_types='+','.join('c' if i in cats else 'q' for i in range(X.shape[1])))
    for k,v in meta.items(): np.save(T+k+'.npy',np.asarray(v,'f4')); a.append(f'{k}={T}{k}.npy')
    a+=[f'{k}={v}' for k,v in ours.items()]
    r=subprocess.run(a,capture_output=True,text=True)
    if r.returncode: raise RuntimeError(r.stderr[-300:].strip())
    out=[]
    for f in ('x','xt'):
        r=subprocess.run([B,'predict','output=margin',f'model={T}m.orge',f'data={T}{f}.npy',f'out={T}p.npy'],capture_output=True,text=True)
        if r.returncode: raise RuntimeError(r.stderr[-300:].strip())
        out.append(np.load(T+'p.npy').astype('f8'))
    return out
def run(name,X,y,Xt,cats=(),loss='RMSE',theirs={},ours={},rounds=20,meta={},tol=2e-5,evaluate=False):
    if only and only not in name: return
    p={'loss_function':loss,'learning_rate':.1,'has_time':True,'random_strength':0,'bootstrap_type':'No','iterations':rounds,'thread_count':4,'logging_level':'Silent','allow_writing_files':False,'random_seed':1,**theirs}
    p={k:v for k,v in p.items() if v is not None}
    pm={'weight':meta['weight']} if 'weight' in meta else {}
    if evaluate: p['use_best_model']=False
    m=cb.train(pool(X,y,cats,**pm),p,**({'eval_set':pool(Xt,np.zeros(len(Xt)) if loss=='RMSE' else np.arange(len(Xt))%2,cats)} if evaluate else {}))
    q={'objective':OBJ[loss],'learning_rate':.1,'has_time':1,'random_strength':0,'bootstrap_type':'No',**ours}
    q={k:','.join(v) if isinstance(v,list) else int(v) if isinstance(v,bool) else v for k,v in q.items() if v is not None}
    if evaluate: np.save(T+'zero.npy',np.zeros(len(Xt),'f4')); q['eval.data']=T+'xt.npy'; q['eval.label']=T+'zero.npy'; q['eval.feature_types']=','.join('c' if i in cats else 'q' for i in range(X.shape[1]))
    if loss=='MultiClass': q['num_class']=int(y.max())+1
    want=[np.asarray(m.predict(pool(Z,None,cats),prediction_type='RawFormulaVal')).reshape(len(Z),-1) for Z in (X,Xt)]
    try: got=[g.reshape(w.shape) for g,w in zip(train(X,y,Xt,cats,q,rounds,meta),want)]
    except RuntimeError as e: counts['bad']+=1; print('BAD ',name,e); return
    e=[np.abs(g-w).max()/max(1,np.abs(w).max()) for g,w in zip(got,want)]
    ok=max(e)<=tol; counts['ok' if ok else 'bad']+=1
    note=''
    if not ok:
        # The first tree that differs.
        for i in range(1,rounds+1):
            w=np.asarray(m.predict(pool(X,None,cats),prediction_type='RawFormulaVal',ntree_end=i)).reshape(len(X),-1)
            r=subprocess.run([B,'predict','output=margin',f'last_round={i}',f'model={T}m.orge',f'data={T}x.npy',f'out={T}p.npy'],capture_output=True,text=True)
            if r.returncode: note=r.stderr[-200:]; break
            if np.abs(np.load(T+'p.npy').reshape(w.shape)-w).max()>tol*max(1,np.abs(w).max()): note=f'first different tree {i-1}'; break
    print('ok  ' if ok else 'BAD ',name,'train %.1e test %.1e'%tuple(e),note)
def borders(name,x,method,count):
    """Both choose borders for one column; a model with many deep trees on y=x shows orge's."""
    if only and only not in name: return
    x=x.astype('f4').reshape(-1,1); q=cb.Pool(x,x[:,0]); q.quantize(border_count=count,feature_border_type=method); q.save_quantization_borders(T+'b.txt')
    want=[float(l.split()[1]) for l in open(T+'b.txt')]
    train(x,x[:,0],x,(),{'depth':6,'border_count':count,'feature_border_type':method,'bootstrap_type':'No','random_strength':0},100,{})
    d=subprocess.run([B,'dump',f'model={T}m.orge','format=json'],capture_output=True,text=True).stdout; got=set()
    def walk(n):
        if 'children' in n: got.add(n['split_condition']); [walk(c) for c in n['children']]
    [walk(t) for t in json.loads(d)]
    def cost(b):
        w=np.histogram(x,np.concatenate([[-np.inf],np.sort(b),[np.inf]]))[0].astype('f8')
        return (w*np.log(w+1e-8)).sum() if method=='MinEntropy' else -np.log(w+1e-8).sum()
    a,b=cost(sorted(got)),cost(want); ok=len(got)==len(want) and abs(a-b)<=1e-9*abs(b); counts['ok' if ok else 'bad']+=1
    print('ok  ' if ok else 'BAD ',name,len(got),len(want),a,b)
if __name__=='__main__':
    r=np.random.RandomState(1); n=2000
    def mk(n):
        X=r.randn(n,8).astype('f4'); c=np.stack([r.randint(0,k,n) for k in (2,5,12,40)],1); X[:,4:]=c
        f=X[:,0]+.5*X[:,1]**2-X[:,2]*X[:,3]+np.sin(c[:,1]*2.)+np.cos(c[:,2]*3.)+(c[:,3]%5)*.4*(c[:,2]%2)-.5*c[:,0]
        return X,f
    X,f=mk(n); Xt,ft=mk(800); y=f+r.randn(n)*.3; yb=(y>1)*1.; ym=np.digitize(y,[0,1,2])*1.; soft=1/(1+np.exp(-(f-1)))
    N=X[:,:4]; Nt=Xt[:,:4]; C=(4,5,6,7); w=r.rand(n)+.1
    Nm=N.copy(); Nm[r.rand(*N.shape)<.15]=np.nan; Nmt=Nt.copy(); Nmt[r.rand(*Nt.shape)<.15]=np.nan
    cnt=r.poisson(np.exp(f/3))*1.
    run('num rmse',N,y,Nt); run('num logloss',N,yb,Nt,loss='Logloss'); run('num multi',N,ym,Nt,loss='MultiClass')
    run('num rmse 1 tree depth 1',N,y,Nt,theirs={'depth':1},ours={'depth':1},rounds=1)
    run('num missing',Nm,y,Nmt); run('num missing max',Nm,y,Nmt,theirs={'nan_mode':'Max'},ours={'nan_mode':'Max'})
    run('num weights',N,y,Nt,meta={'weight':w}); run('num weights logloss',N,yb,Nt,loss='Logloss',meta={'weight':w})
    run('num l2score',N,y,Nt,theirs={'score_function':'L2'},ours={'score_function':'L2'})
    run('num poisson',N,cnt,Nt,loss='Poisson',ours={'base_score':1,'boost_from_average':0}); run('num soft labels',N,soft,Nt,loss='CrossEntropy')
    run('num gradient',N,yb,Nt,loss='Logloss',theirs={'leaf_estimation_method':'Gradient'},ours={'leaf_estimation_method':'Gradient'})
    run('num no backtracking',N,yb,Nt,loss='Logloss',theirs={'leaf_estimation_backtracking':'No'},ours={'leaf_estimation_backtracking':'No'})
    for b in ('Median','UniformAndQuantiles','Uniform','GreedyLogSum','GreedyMinEntropy'):
        run('num borders '+b,N,y,Nt,theirs={'feature_border_type':b,'border_count':32},ours={'feature_border_type':b,'border_count':32})
    # These two minimise a cost exactly. Several choices can cost the same, so the cost is what must agree.
    for b in ('MinEntropy','MaxLogSum'):
        for c in (2,3,10,32):
            for i,x in enumerate((N[:,0],np.round(N[:,1]*20)/20,np.round(N[:,2]*3))): borders(f'borders {b} {c} column {i}',x,b,c)
    run('num rounded',np.round(N*3),y,np.round(Nt*3)); run('num bfa logloss',N,yb,Nt,loss='Logloss',theirs={'boost_from_average':True},ours={'boost_from_average':1})
    run('num no bfa',N,y,Nt,theirs={'boost_from_average':False},ours={'boost_from_average':0,'base_score':0})
    run('num auto rate',N,yb,Nt,loss='Logloss',theirs={'learning_rate':None},ours={'learning_rate':None})
    run('num auto rate rmse',N,y,Nt,theirs={'learning_rate':None},ours={'learning_rate':None})
    run('num auto rate multi',N,ym,Nt,loss='MultiClass',theirs={'learning_rate':None},ours={'learning_rate':None})
    run('num ordered',N,y,Nt,theirs={'boosting_type':'Ordered'},ours={'boosting_type':'Ordered'})
    run('num ordered logloss',N,yb,Nt,loss='Logloss',theirs={'boosting_type':'Ordered'},ours={'boosting_type':'Ordered'})
    big={'one_hot_max_size':255}
    run('onehot',X,yb,Xt,C,'Logloss',big,big); run('onehot rmse',X,y,Xt,C,'RMSE',big,big)
    s1={'max_ctr_complexity':1}
    run('ctr counter',X,yb,Xt,C,'Logloss',{**s1,'simple_ctr':'Counter'},{**s1,'simple_ctr':'Counter'})
    run('ctr borders',X,yb,Xt,C,'Logloss',{**s1,'simple_ctr':'Borders'},{**s1,'simple_ctr':'Borders'})
    run('ctr simple',X,yb,Xt,C,'Logloss',s1,s1); run('ctr simple rmse',X,y,Xt,C,'RMSE',s1,s1); run('ctr simple multi',X,ym,Xt,C,'MultiClass',s1,s1)
    for k in ('Buckets','BinarizedTargetMeanValue','Borders:TargetBorderCount=3','Borders:Prior=0/1:Prior=0.7/1:CtrBorderCount=7'):
        run('ctr '+k,X,y,Xt,C,'RMSE',{**s1,'simple_ctr':k},{**s1,'simple_ctr':k})
    c4={'max_ctr_complexity':4}
    run('comb 2',X,yb,Xt,C,'Logloss',{'max_ctr_complexity':2},{'max_ctr_complexity':2})
    run('comb default',X,yb,Xt,C,'Logloss'); run('comb 200 rounds',X,yb,Xt,C,'Logloss',rounds=200); run('comb 4',X,yb,Xt,C,'Logloss',c4,c4); run('comb rmse',X,y,Xt,C,'RMSE',c4,c4); run('comb multi',X,ym,Xt,C,'MultiClass',c4,c4)
    run('comb onehot 5',X,yb,Xt,C,'Logloss',{**c4,'one_hot_max_size':5},{**c4,'one_hot_max_size':5})
    run('comb model size',X,yb,Xt,C,'Logloss',{**c4,'model_size_reg':0},{**c4,'model_size_reg':0})
    run('comb weights',X,yb,Xt,C,'Logloss',c4,c4,meta={'weight':w})
    run('comb limit',X,yb,Xt,C,'Logloss',{**c4,'ctr_leaf_count_limit':10},{**c4,'ctr_leaf_count_limit':10})
    run('comb per feature',X,yb,Xt,C,'Logloss',{**c4,'per_feature_ctr':['6:Borders:Prior=0.2']},{**c4,'per_feature_ctr':'6:Borders:Prior=0.2'})
    run('comb ordered',X,yb,Xt,C,'Logloss',{**c4,'boosting_type':'Ordered'},{**c4,'boosting_type':'Ordered'})
    run('comb ordered rmse',X,y,Xt,C,'RMSE',{**c4,'boosting_type':'Ordered'},{**c4,'boosting_type':'Ordered'})
    same=lambda nm,d,loss='Logloss',**k: run(nm,X,y if loss=='RMSE' else yb,Xt,C,loss,{**c4,**d},{**c4,**d},**k)
    for t in ('Full','SkipTest'): same('param counter '+t,{'counter_calc_method':t,'simple_ctr':'Counter','combinations_ctr':'Counter'},evaluate=True)
    same('param target borders',{'ctr_target_border_count':4},'RMSE'); same('param depth 9',{'depth':9}); same('param l2 0',{'l2_leaf_reg':0},'RMSE'); same('param l2 20',{'l2_leaf_reg':20})
    same('param store all',{'store_all_simple_ctr':True,'ctr_leaf_count_limit':8}); same('param leaf iterations',{'leaf_estimation_iterations':7}); same('param border_count 5',{'border_count':5})
    same('param gradient leaves',{'leaf_estimation_method':'Gradient','leaf_estimation_iterations':5}); same('param fold multiplier',{'boosting_type':'Ordered','fold_len_multiplier':1.3})
    same('param model size 3',{'model_size_reg':3}); same('param combinations_ctr',{'combinations_ctr':['Borders:Prior=0.4','Counter:CtrBorderCount=5']})
    run('param ordered weights',X,yb,Xt,C,'Logloss',{**c4,'boosting_type':'Ordered'},{**c4,'boosting_type':'Ordered'},meta={'weight':w})
    run('param ordered multi',X,ym,Xt,C,'MultiClass',{'boosting_type':'Ordered'},{'boosting_type':'Ordered'})
    fw=[1,.5,2,1,1,.7,1.5,.3]
    run('param feature weights',X,yb,Xt,C,'Logloss',{'feature_weights':fw},{},meta={'feature_weights':fw})
    Q=X.copy(); Q[r.rand(n)<.1,6]=np.nan; Qt=Xt.copy(); Qt[r.rand(800)<.1,6]=np.nan
    run('param missing categories',Q,yb,Qt,C,'Logloss',c4,c4); run('param missing onehot',Q,yb,Qt,C,'Logloss',big,big)
    print(counts); sys.exit(counts['bad']>0)
