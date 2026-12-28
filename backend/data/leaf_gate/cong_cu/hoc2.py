import sys,numpy as np,collections,glob
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
S=sys.argv[1]; Z=[np.load(f) for f in sorted(glob.glob(S+"/b?.npz"))]; D={k:np.concatenate([z[k] for z in Z]) for k in Z[0].files}
mode=sys.argv[3] if len(sys.argv)>3 else "dino"
G=[np.load(f) for f in sorted(glob.glob(S+"/[fg]?.npz"))]; ix={}; dn=np.concatenate([g["dino"] for g in G]); da=np.concatenate([g["dino_aug"] for g in G])
for i,f in enumerate(np.concatenate([g["files"] for g in G])): ix[f]=i
if mode=="full": D={"files":np.array(list(ix)),"bio":dn[list(ix.values())],"bio_aug":da[list(ix.values())]}
else:
    k=np.array([f in ix for f in D["files"]]); D={a:v[k] for a,v in D.items()}; j=[ix[f] for f in D["files"]]
    if mode=="dino": D["bio"],D["bio_aug"]=dn[j],da[j]
    if mode=="hai": D["bio"],D["bio_aug"]=np.concatenate([D["bio"],dn[j]],1),np.concatenate([D["bio_aug"],da[j]],1)
o=np.argsort(D["files"]); D={k:v[o] for k,v in D.items()}
src=np.array(["tea_local" if "my_key" in f else f.split("/anh/")[1].split("/")[0] for f in D["files"]])
PL=["plantvillage","plantdoc","mango","bracol","flowers","rocole","beans","cowpea","chili","rice","guava","lathuoc","mit","camchanh","saurieng","trau","caosu","caycanh"]
y=np.array([0 if s.startswith("tea") else 1 if s in PL else 2 for s in src])
hold=np.random.RandomState(0).rand(len(src))<.3
Ttea=["tea_bd2","tea_srilanka"]; Tneg=["rocole","beans","cowpea","chili","rice","guava","food","imagenette","saurieng","trau","caosu"]
test=np.isin(src,Ttea+Tneg)|((src=="tea_bd")&hold); tr=~test
unit=lambda a:a/np.linalg.norm(a,axis=1,keepdims=True)
def weights(a):
    n=collections.Counter(src[a]); w=np.array([1/n[q] for q in src[a]])**.5
    for c in range(3): w[y[a]==c]/=w[y[a]==c].sum()
    return np.concatenate([w,w])*len(w)/6
def fit(a,C):
    X=np.concatenate([D["bio"][a],D["bio_aug"][a]]); m,s=X.mean(0),X.std(0)+1e-6
    return m,s,LogisticRegression(C=C,max_iter=300).fit((X-m)/s,np.concatenate([y[a]]*2),sample_weight=weights(a))
def p(M,X): return M[2].predict_proba((X-M[0])/M[1])
if __name__=="__main__":
    C=float(sys.argv[2]); P=np.zeros((len(src),3))
    for s in sorted(set(src[tr])): P[tr&(src==s)]=p(fit(tr&(src!=s),C),D["bio"][tr&(src==s)])
    np.save(f"{S}/loso_{C}.npy",P); q=P[:,0]; t=y[tr]==0; pl=tr&(y<2); th=np.quantile(q[tr][t],.05)
    print(f"{mode} C={C} n={tr.sum()} AUC tất cả {roc_auc_score(t,q[tr]):.4f} | chỉ cây {roc_auc_score(y[pl]==0,q[pl]):.4f} | ngưỡng giữ 95% chè={th:.4f}, tỉ lệ nhận:",{s:round(float((q[tr&(src==s)]>=th).mean()),2) for s in sorted(set(src[tr]))})
