"""Training parity with XGBoost. Run with an optional filter: `training.py [part of a case name]`."""
from common import *
r=np.random.RandomState(1)
n=3000
def mk(n):
    X=r.randn(n,6).astype('f4'); f=X[:,0]+.5*X[:,1]**2-X[:,2]*X[:,3]; return X,f
X,f=mk(n); Xt,ft=mk(1000)
y=f+r.randn(n)*.3; yt=ft+r.randn(1000)*.3
yb=(y>.5)*1.;ybt=(yt>.5)*1.
Xm=X.copy(); Xm[r.rand(*X.shape)<.2]=np.nan
w,wt=r.rand(n).astype('f4'),r.rand(1000).astype('f4')
pos,post=np.exp(f/3)+.01,np.exp(ft/3)+.01; cnt,cntt=r.poisson(np.exp(f/3))*1.,r.poisson(np.exp(ft/3))*1.
cls,clst=np.digitize(y,[-.5,.5,1.5])*1.,np.digitize(yt,[-.5,.5,1.5])*1.
M=lambda *a:list(a)
for ww in (0,1):
    mt=({},{}) if not ww else ({'weight':w},{'weight':wt}); s=' w' if ww else ''
    run('metrics reg'+s,X,y,{'eval_metric':M('rmse','mae','mape','mphe')},4,Xt,yt,*mt)
    run('metrics pos'+s,X,pos,{'objective':'reg:gamma','eval_metric':M('rmsle','gamma-deviance','gamma-nloglik','tweedie-nloglik@1.3')},4,Xt,post,*mt)
    run('metrics count'+s,X,cnt,{'objective':'count:poisson','eval_metric':M('poisson-nloglik','tweedie-nloglik@1.5')},4,Xt,cntt,*mt)
    run('metrics bin'+s,X,yb,{'objective':'binary:logistic','eval_metric':M('logloss','error','error@0.7','auc','aucpr','ams@0')},4,Xt,ybt,*mt)
    run('metrics multi'+s,X,cls,{'objective':'multi:softprob','num_class':4,'eval_metric':M('mlogloss','merror','auc','aucpr')},4,Xt,clst,*mt)
    run('metrics quantile'+s,X,y,{'objective':'reg:quantileerror','quantile_alpha':'[0.1,0.5,0.9]','eval_metric':'quantile'},4,Xt,yt,*mt)
    run('metrics expectile'+s,X,y,{'objective':'reg:expectileerror','expectile_alpha':'[0.1,0.5]'},4,Xt,yt,*mt)
    run('metrics normal'+s,X,y,{'objective':'reg:normal'},4,Xt,yt,*mt)
    run('metrics cox'+s,X,np.where(r.rand(n)<.3,-pos,pos),{'objective':'survival:cox'},4,Xt,post,*mt)
    lo,hi=pos,np.where(r.rand(n)<.3,np.inf,pos*(1+(r.rand(n)<.5)))
    for dist in ('normal','logistic','extreme'):
        run('metrics aft '+dist+s,X,None,{'objective':'survival:aft','aft_loss_distribution':dist,'aft_loss_distribution_scale':1.2,'eval_metric':M('aft-nloglik','interval-regression-accuracy')},4,meta={**mt[0],'label_lower_bound':lo,'label_upper_bound':hi})
def groups(n):
    g=[]
    while sum(g)<n: g.append(min(r.randint(2,40),n-sum(g)))
    return g
g,gt=groups(n),groups(1000)
rel,relt=np.clip(np.digitize(y,[0,.5,1,2]),0,4)*1.,np.clip(np.digitize(yt,[0,.5,1,2]),0,4)*1.
for gw in (0,1):
    mt=({'group':g,**({'weight':r.rand(len(g)).astype('f4')} if gw else {})},{'group':gt,**({'weight':r.rand(len(gt)).astype('f4')} if gw else {})}); s=' gw' if gw else ''
    run('rank ndcg'+s,X,rel,{'objective':'rank:ndcg','eval_metric':M('ndcg','ndcg@5','ndcg@3-','ndcg-','auc')},4,Xt,relt,*mt)
    run('rank ndcg mean'+s,X,rel,{'objective':'rank:ndcg','lambdarank_pair_method':'mean','lambdarank_num_pair_per_sample':2},4,Xt,relt,*mt)
    run('rank ndcg unbiased'+s,X,rel,{'objective':'rank:ndcg','lambdarank_unbiased':1},4,Xt,relt,*mt)
    run('rank pairwise'+s,X,rel,{'objective':'rank:pairwise'},4,Xt,relt,*mt)
    run('rank map'+s,X,(rel>2)*1.,{'objective':'rank:map','eval_metric':M('map','map@4','pre','pre@3','map-','aucpr')},4,Xt,(relt>2)*1.,*mt)
# Parameters that no other case sets.
for nm,XX,yy,k,mt in [('base_score',X,y,{'base_score':.7},{}),('base_score list',X,cls,{'base_score':'[0.1,0.2,0.3,0.4]','objective':'multi:softprob','num_class':4},{}),
    ('base_score logistic',X,yb,{'base_score':.3,'objective':'binary:logistic'},{}),('no boost_from_average',X,yb,{'boost_from_average':0,'base_score':.5,'objective':'binary:logistic'},{}),
    ('boost_from_average with base_score',X,yb,{'boost_from_average':1,'base_score':.5,'objective':'binary:logistic'},{}),
    ('base_margin',X,yb,{'objective':'binary:logistic'},{'base_margin':(X[:,0]*.3).astype('f4')}),('base_margin dart',X,y,{'booster':'dart','rate_drop':.4},{'base_margin':(X[:,0]*.3).astype('f4')}),
    ('base_margin linear',X,y,{'booster':'gblinear','nthread':1},{'base_margin':(X[:,0]*.3).astype('f4')}),
    ('reg:linear',X,y,{'objective':'reg:linear'},{}),('sparse_threshold 0',Xm,y,{'sparse_threshold':0},{}),('sparse_threshold 1',Xm,y,{'sparse_threshold':1},{}),
    ('opt_dense_col',Xm,y,{'tree_method':'exact','opt_dense_col':.9},{}),('opt_dense_col low',Xm,y,{'tree_method':'exact','opt_dense_col':.5},{}),
    ('no default metric',X,y,{'disable_default_eval_metric':1,'eval_metric':'mae'},{}),('normal metric',X,y,{'objective':'reg:normal','eval_metric':'normal-nloglik'},{}),
    ('cox metric',X,pos,{'objective':'survival:cox','eval_metric':'cox-nloglik'},{}),('max_cached_hist_node',X,y,{'max_cached_hist_node':4,'max_depth':7},{}),
    ('tolerance',Xm,yb,{'booster':'gblinear','updater':'coord_descent','tolerance':.05,'nthread':1},{})]:
    run('param '+nm,XX,yy,k,4,meta=mt)
for nm,k in [('no normalization',{'lambdarank_normalization':0}),('no score normalization',{'lambdarank_score_normalization':0}),('bias norm',{'lambdarank_unbiased':1,'lambdarank_bias_norm':2}),('linear gain',{'ndcg_exp_gain':0}),
    ('linear gain unbiased',{'ndcg_exp_gain':0,'lambdarank_unbiased':1}),('pairs',{'lambdarank_num_pair_per_sample':3}),('mean, no normalization',{'lambdarank_pair_method':'mean','lambdarank_normalization':0})]:
    run('rank '+nm,X,rel,{'objective':'rank:ndcg',**k},4,Xt,relt,{'group':g},{'group':gt})
for tm in ('hist','approx','exact'):
    for nm,XX,yy,k in [('reg',X,y,{}),('bin miss',Xm,yb,{'objective':'binary:logistic'}),('gamma',X,y,{'gamma':3,'lambda':2,'alpha':.3}),('mono',X,y,{'monotone_constraints':'(1,0,-1)'}),('inter',X,y,{'interaction_constraints':'[[0,1],[2,3]]'}),
        ('subsample',X,yb,{'objective':'binary:logistic','subsample':.5}),('subs+col',Xm,y,{'subsample':.7,'colsample_bytree':.6,'colsample_bylevel':.8}),('forest sub',X,y,{'num_parallel_tree':3,'subsample':.5}),
        ('multi',X,cls,{'objective':'multi:softprob','num_class':4,'subsample':.8})]:
        run(f'{tm} {nm}',XX,yy,{'tree_method':tm,'max_depth':5,**k},4,Xt,ybt if yy is yb else clst if yy is cls else yt)
    run(f'{tm} weights',X,yb,{'tree_method':tm,'objective':'binary:logistic'},4,Xt,ybt,{'weight':w},{'weight':wt})
    run(f'{tm} rounded',np.round(X*3),y,{'tree_method':tm},4,np.round(Xt*3),yt)
run('hist gradient sampling',X,yb,{'objective':'binary:logistic','subsample':.4,'sampling_method':'gradient_based'},6,Xt,ybt)
run('exact dir left',Xm,y,{'tree_method':'exact','default_direction':'left'},4)
run('exact dir right',Xm,y,{'tree_method':'exact','default_direction':'right'},4)
run('hist seed_per_iter',X,y,{'subsample':.5,'seed_per_iteration':1},4)
for nm,k in [('dart',{'rate_drop':.3}),('dart weighted',{'rate_drop':.3,'sample_type':'weighted'}),('dart forest norm',{'rate_drop':.3,'normalize_type':'forest'}),('dart one_drop',{'one_drop':1}),('dart one weighted',{'one_drop':1,'sample_type':'weighted'}),('dart skip',{'rate_drop':.5,'skip_drop':.5}),('dart parallel',{'rate_drop':.3,'num_parallel_tree':2,'subsample':.5}),('dart none',{})]:
    run(nm,X,y,{'booster':'dart',**k},12,Xt,yt)
run('dart multi',X,cls,{'booster':'dart','rate_drop':.3,'objective':'multi:softprob','num_class':4},8,Xt,clst)
for nm,k in [('shotgun',{}),('shotgun shuffle',{'feature_selector':'shuffle'}),('cd',{'updater':'coord_descent'}),('cd shuffle',{'updater':'coord_descent','feature_selector':'shuffle'}),('cd random',{'updater':'coord_descent','feature_selector':'random'}),('cd greedy',{'updater':'coord_descent','feature_selector':'greedy','top_k':3}),('cd thrifty',{'updater':'coord_descent','feature_selector':'thrifty','top_k':3})]:
    run('linear '+nm,Xm,yb,{'booster':'gblinear','objective':'binary:logistic','lambda':.01,'alpha':.001,'nthread':1,**k},6,Xt,ybt)
run('linear multi',X,cls,{'booster':'gblinear','objective':'multi:softprob','num_class':4,'nthread':1},6,Xt,clst)
b=run('base model',X,y,{'max_depth':5},5) if not only or 'cont' in only or 'upd' in only else None
if b:
    run('continue',X,y,{'max_depth':3},3,Xt,yt,model=b)
    run('upd refresh',Xm,y+1,{'process_type':'update','updater':'refresh','max_depth':5},5,Xt,yt,model=b)
    run('upd refresh noleaf',Xm,y+1,{'process_type':'update','updater':'refresh','refresh_leaf':0},5,Xt,yt,model=b)
    run('upd prune',X,y,{'process_type':'update','updater':'prune','gamma':20},5,Xt,yt,model=b)
    run('upd refresh,prune',X,y,{'process_type':'update','updater':'refresh,prune','gamma':20,'max_depth':3},5,Xt,yt,model=b)
for tm in ('hist','approx'): run(tm+' forest all sampling',Xm,cls,{'objective':'multi:softprob','num_class':4,'tree_method':tm,'num_parallel_tree':3,'subsample':.7,'colsample_bytree':.7,'colsample_bylevel':.8,'colsample_bynode':.8},3,Xt,clst)
run('feature weights',X,y,{'colsample_bytree':.5,'colsample_bynode':.7},4,meta={'feature_weights':[1,2,3,4,.5,0]})
run('ams untied',X,yb,{'booster':'gblinear','objective':'binary:logistic','eval_metric':['ams@0.15'],'nthread':1},4,Xt,ybt)

# Every objective.
for ww in (None,w):
    def o(name,y,**k): run(name+(' w' if ww is not None else ''),X,y,{'objective':name,'max_depth':4,**k},4,meta={} if ww is None else {'weight':ww})
    o('reg:squaredlogerror',pos);o('reg:squaredlog1perror',pos);o('reg:logistic',(yb+r.rand(n))/2);o('binary:logitraw',yb);o('binary:hinge',yb)
    o('binary:logistic',yb,scale_pos_weight=3);o('binary:logistic',np.clip(r.rand(n)+(yb-.5)*.4,0,1),max_bin=64)
    o('reg:pseudohubererror',y,huber_slope=.7);o('reg:absoluteerror',y);o('reg:gamma',pos);o('reg:tweedie',cnt,tweedie_variance_power=1.3)
    o('reg:normal',y);o('count:poisson',cnt);o('multi:softprob',cls,num_class=4);o('multi:softmax',cls,num_class=4)
    o('reg:quantileerror',y,quantile_alpha='[0.1,0.5,0.9]');o('reg:expectileerror',y,expectile_alpha='[0.2,0.5,0.9]')
    o('survival:cox',np.where(r.rand(n)<.3,-pos,pos))
run('multi target',X,np.c_[y,X[:,1]],{'max_depth':3})
run('forest',X,y,{'num_parallel_tree':3,'colsample_bynode':.5})
for nm,XX,yy,k in [('dense reg',X,y,{'max_depth':4}),('lossguide',X,yb,{'objective':'binary:logistic','grow_policy':'lossguide','max_leaves':40,'max_depth':0}),('reg params',Xm,y,{'lambda':3,'alpha':.5,'gamma':1,'min_child_weight':20,'eta':.1,'max_bin':32}),
    ('max delta step',Xm,yb,{'max_delta_step':.5,'objective':'binary:logistic'}),('colsample',X,y,{'colsample_bytree':.6,'colsample_bylevel':.7,'colsample_bynode':.8,'seed':7}),('sparse',np.where(r.rand(*X.shape)<.9,np.nan,X),yb,{'objective':'binary:logistic'})]: run(nm,XX,yy,k)

# Vector-leaf trees.
def outputs(X,f,n): return np.c_[f,X[:,1]-f*.3,np.abs(f)]+r.randn(n,3)*.2
Y,Yt=outputs(X,f,n),outputs(Xt,ft,1000)
V={'multi_strategy':'multi_output_tree','max_depth':5}
for nm,XX,k in [('def',X,{}),('missing',Xm,{}),('reg',X,{'gamma':3,'lambda':2,'alpha':.3,'min_child_weight':9}),('max_delta',X,{'max_delta_step':.3}),('mono',X,{'monotone_constraints':'(1,0,-1)'}),('inter',X,{'interaction_constraints':'[[0,1],[2,3]]'}),
    ('subsample',X,{'subsample':.5}),('gradient sampling',X,{'subsample':.4,'sampling_method':'gradient_based'}),('columns',Xm,{'colsample_bytree':.6,'colsample_bylevel':.8,'colsample_bynode':.8}),('forest',X,{'num_parallel_tree':3,'subsample':.6}),
    ('lossguide',X,{'grow_policy':'lossguide','max_leaves':25,'max_depth':0}),('leaves',X,{'max_leaves':11}),('deep',X,{'max_depth':9,'min_child_weight':0}),('dart',X,{'booster':'dart','rate_drop':.3}),
    ('projected',X,{'multi_projection_ratio':.7,'gamma':1}),('projected 1',Xm,{'multi_projection_ratio':.4,'subsample':.6}),('projected mvs',X,{'multi_projection_ratio':.7,'subsample':.4,'sampling_method':'gradient_based'}),('sparse',np.where(r.rand(*X.shape)<.9,np.nan,X),{})]:
    run('vector '+nm,XX,Y,{**V,**k},4,Xt,Yt)
run('vector weights',X,Y,V,4,Xt,Yt,{'weight':w},{'weight':wt})
run('vector softprob',X,cls,{**V,'objective':'multi:softprob','num_class':4},4,Xt,clst)
run('vector softprob projected',X,cls,{**V,'objective':'multi:softprob','num_class':4,'multi_projection_ratio':.5},4,Xt,clst)
run('vector logistic',X,(Y>.5)*1.,{**V,'objective':'binary:logistic'},4,Xt,(Yt>.5)*1.)
run('vector quantile',X,y,{**V,'objective':'reg:quantileerror','quantile_alpha':'[0.1,0.5,0.9]'},4,Xt,yt)
run('vector absolute',X,Y,{**V,'objective':'reg:absoluteerror'},4,Xt,Yt)

# Categorical features.
r=np.random.RandomState(5)
def cat(n):
    X=np.c_[r.randint(0,6,n),r.randint(0,40,n),r.randn(n),r.randint(0,300,n)].astype('f4')
    f=np.isin(X[:,0],[1,4])*1.+np.sin(X[:,1]*7)+.5*X[:,2]+np.cos(X[:,3]*3)*.5
    return X,f+r.randn(n)*.3
X,y=cat(4000); Xt,yt=cat(1000); types=['c','c','q','c']
Xm=X.copy(); Xm[r.rand(*X.shape)<.2]=np.nan
m={'feature_types':types}
for tm in ('hist','approx'):
  for nm,XX,k in [('def',X,{}),('missing',Xm,{}),('onehot10',X,{'max_cat_to_onehot':10}),('thr1',Xm,{'max_cat_to_onehot':1}),('thr1 max8',X,{'max_cat_to_onehot':1,'max_cat_threshold':8}),('part mono',X,{'max_cat_to_onehot':5,'monotone_constraints':'(0,0,1,0)'}),('lossguide',Xm,{'max_cat_to_onehot':5,'grow_policy':'lossguide','max_leaves':30,'max_depth':0}),('reg',X,{'max_cat_to_onehot':5,'lambda':5,'alpha':1,'gamma':2,'min_child_weight':20})]:
    run(f'cat {tm} {nm}',XX,y,{'tree_method':tm,**k},4,Xt,yt,m,m)
    run(f'cat {tm} {nm} bin',XX,(y>.5)*1.,{'tree_method':tm,'objective':'binary:logistic',**k},4,Xt,(yt>.5)*1.,m,m)
Xs=X.copy(); Xs[r.rand(*X.shape)<.9]=np.nan
run('cat sparse',Xs,y,{'max_cat_to_onehot':5},4,Xt,yt,m,m)
VC={**V}
Yc=np.c_[y,-y+X[:,2],np.abs(y)]
for nm,XX,k in [('def',X,{}),('missing',Xm,{}),('onehot',Xm,{'max_cat_to_onehot':50}),('thr1 max8',X,{'max_cat_to_onehot':1,'max_cat_threshold':8}),('projected',X,{'multi_projection_ratio':.7})]: run('vector cat '+nm,XX,Yc,{**VC,**k},4,meta=m)
finish()
