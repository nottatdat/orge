"""table.py DATA:TURNS,... OUT.jsonl: all libraries in turns on one machine, 16 threads; table_md.py makes the table of BENCHMARKS.md from OUT.
Nothing is timed through Python except CatBoost on the large sets. orge runs as a program, XGBoost and LightGBM through C (native.c), CatBoost as its
command line program with its own clock, which leaves out reading and preparing. For the others the time is preparation from arrays in memory plus training.
Needs .venv-ref, the data (fetch.py), .build/orge-release, CatBoost's command line program (CATBOOST=PATH), and
cc -O2 -o .build/bench-native bench/native.c -ldl -lm"""
import sys,os,json,subprocess,tempfile,time,glob,numpy as np
H=os.path.dirname(os.path.abspath(__file__));R=os.path.dirname(H);sys.path.insert(0,H)
import run;S=run.S;from sklearn.metrics import roc_auc_score
V=glob.glob(R+'/.venv-ref/lib/python3*/site-packages')[0];SO=dict(xgboost=V+'/xgboost/lib/libxgboost.so',lightgbm=V+'/lightgbm/lib/lib_lightgbm.so');TH=16;BIG=['higgs1m','higgs','epsilon','mslr']
env=dict(os.environ,OMP_NUM_THREADS=str(TH),LD_LIBRARY_PATH=V+'/xgboost_cpu.libs');out=open(sys.argv[2],'a')
def sh(a,**k):
    q=subprocess.run(a,capture_output=True,text=True,**k)
    if q.returncode:raise RuntimeError((q.stdout+q.stderr)[-500:])
    return q.stdout
def orge(mode,name,d,cats,cols,more=()):
    rounds,P=S.params(mode,name,'matched',0,TH);B=R+'/.build/orge-release';ty=['feature_types='+','.join('c' if i in cats else 'q' for i in range(cols))] if cats else []
    a=[B,'train',f'data={d}x.npy',f'label={d}y.npy',f'rounds={rounds}',f'model_out={d}m.orge','timing=1','verbose_eval=0']+ty+[f'{k}={v}' for k,v in P.items()]+list(more)
    if os.path.exists(d+'group.npy'):a.append(f'group={d}group.npy')
    w=[l for l in sh(a).splitlines() if l.startswith('load ')][-1].split();sh([B,'predict',f'model={d}m.orge',f'data={d}xt.npy',f'out={d}o.npy',f'nthread={TH}']+ty);return float(w[3])+float(w[5]),np.load(d+'o.npy').ravel(),rounds
def native(l,name,d):
    rounds,P=S.params(l,name,'matched',0,TH);a,b=map(float,sh([R+'/.build/bench-native',l,SO[l],d,str(rounds),d+l+'.bin',' '.join(f'{k}={v}' for k,v in P.items())],env=env).split());return a+b,np.fromfile(d+l+'.bin','f4'),rounds
def catpy(name,d):
    rounds,P=S.params('catboost',name,'matched',0,TH);j=json.loads(sh([sys.executable,H+'/worker.py',json.dumps(dict(lib='catboost',params=P,rounds=rounds,dir=d,out=d+'c.npy',keep=None))]).splitlines()[-1]);return j['prepare']+j['train'],np.load(d+'c.npy').ravel(),rounds,j['prepare']
def catfiles(name,d,cats,cols):
    rank=S.TASK[name]=='rank';g=np.repeat(np.arange(len(np.load(d+'group.npy'))),np.load(d+'group.npy').astype('i8')) if rank else None
    for f in('x','xt'):
        z=np.load(d+f+'.npy');y=np.load(d+'y.npy') if f=='x' else np.zeros(len(z));C=[[repr(float(v)) for v in y]]+([[str(v) for v in g]] if rank and f=='x' else [['0']*len(z)] if rank else [])
        for i in range(cols):C.append([str(int(v)) if v==v else '-1' for v in z[:,i]] if i in cats else [('%.9g'%v) if v==v else 'nan' for v in z[:,i]])
        with open(d+f+'.tsv','w') as h:h.writelines('\t'.join(t)+'\n' for t in zip(*C))
    with open(d+'cd','w') as h:h.write('0\tLabel\n'+('1\tGroupId\n' if rank else ''));h.writelines(f'{1+rank+i}\t{"Categ" if i in cats else "Num"}\n' for i in range(cols))
def catcli(name,d,yt):
    rounds,p=S.params('catboost',name,'matched',0,TH);td=tempfile.mkdtemp(dir=d);B=os.environ['CATBOOST']
    sh([B,'fit','--learn-set',d+'x.tsv','--cd',d+'cd','--iterations',str(rounds),'--learning-rate',str(p['learning_rate']),'--depth',str(p['depth']),'--loss-function',p['loss_function'],'-T',str(TH),'--random-seed',str(p['random_seed']),'--train-dir',td,'-m',d+'cb.cbm','--logging-level','Silent'],cwd=d)
    t=float([x for x in open(td+'/time_left.tsv').read().split('\n') if x][-1].split('\t')[1])/1000
    sh([B,'calc','-m',d+'cb.cbm','--input-path',d+'xt.tsv','--cd',d+'cd','-o',d+'pr.tsv','--prediction-type','Probability' if p['loss_function'] in('Logloss','MultiClass') else 'RawFormulaVal','-T',str(TH)],cwd=d)
    A=np.loadtxt(d+'pr.tsv',skiprows=1).reshape(len(yt),-1);K=S.CLASSES.get(name,1);return t,(A[:,-K:] if K>1 else A[:,-1]).astype('f4').ravel(),rounds
def score(name,yt,p,gt):
    r=run.score(S.TASK[name],yt,p,gt)
    if S.TASK[name]=='multi':
        q=p.reshape(len(yt),-1);r['auc']=float(np.mean([roc_auc_score(yt==k,q[:,k]) for k in np.unique(yt).astype(int)]))
    return r
if run.game():sys.exit('a game is running')
with tempfile.TemporaryDirectory(dir=R+'/.data',prefix='run-') as tmp:
    for spec in sys.argv[1].split(','):
        name,turns=spec.split(':');turns=int(turns);d,yt,gt,cats,cols=run.prepare(name,tmp);open(d+'cats.txt','w').write(''.join('c' if i in cats else 'q' for i in range(cols)));big=name in BIG
        J={'orge':lambda:orge('orge',name,d,cats,cols),'xgboost':lambda:native('xgboost',name,d),'lightgbm':lambda:native('lightgbm',name,d)}
        if cats:
            J['orge-ctr']=lambda:orge('orge-ctr',name,d,cats,cols)
            if name!='abalone':J['orge-255']=lambda:orge('orge',name,d,cats,cols,['max_categories=255'])
        prep=None
        if big:J['catboost']=lambda:catpy(name,d)[:3]
        else:catfiles(name,d,cats,cols);t,p,_,prep=catpy(name,d);prep=[prep,t];J['catboost']=lambda:catcli(name,d,yt)
        T={k:[] for k in J};P={};N={};bad=set();L=list(J)
        for t in range(0 if big and turns==1 else -1,turns):
            for l in L[t%len(L):]+L[:t%len(L)]:
                if run.game():sys.exit('a game is running; stopped')
                if l in bad:continue
                try:a,P[l],N[l]=J[l]()
                except RuntimeError as e:print(name,l,'FAILED',str(e)[-300:].replace('\n',' '),flush=True);bad.add(l);continue
                if t>=0:T[l].append(a)
        for l in L:
            if l in bad:continue
            sc=score(name,yt,P[l],gt);r=dict(data=name,lib=l,rounds=N[l],seconds=float(np.median(T[l])),all=T[l],score=sc,cat_python=prep if l=='catboost' else None,load=os.getloadavg()[0],at=time.strftime('%F %T'));out.write(json.dumps(r)+'\n');out.flush()
            print(f"{name:10s} {l:13s} {N[l]:5d} trees {r['seconds']:8.3f} s ({min(T[l]):.3f}-{max(T[l]):.3f}, n={len(T[l])})  "+' '.join(f'{k} {v:.5f}' for k,v in sc.items())+(f'  python prepare/total {prep[0]:.2f}/{prep[1]:.2f}' if l=='catboost' and prep else ''),flush=True)
        for f in glob.glob(d+'*.tsv'):os.remove(f)
