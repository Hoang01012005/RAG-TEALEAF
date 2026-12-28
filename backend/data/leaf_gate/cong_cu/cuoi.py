import sys; from hoc2 import *
from sklearn.model_selection import StratifiedKFold; from concurrent.futures import ThreadPoolExecutor
P=np.zeros((len(src),3)); F=list(StratifiedKFold(5,shuffle=True,random_state=1).split(src,src)); allb=np.ones(len(src),bool)
def one(f):
    a=np.zeros(len(src),bool); a[f[0]]=True; P[f[1]]=p(fit(a,.003),D["bio"][f[1]])
def fin(_):
    M=fit(allb,.003); assert list(M[2].classes_)==[0,1,2]; np.savez(S+"/head.npz",mean=M[0].astype("f4"),scale=M[1].astype("f4"),weight=M[2].coef_.astype("f4"),bias=M[2].intercept_.astype("f4"))
with ThreadPoolExecutor(6) as e: j=e.submit(fin,0); list(e.map(one,F)); j.result()
q=P[:,0]; print("số ảnh",len(src))
for s in sorted(set(src),key=lambda a:(not a.startswith("tea"),a)):
    k=q[src==s]; print(f"{s:13} n={len(k):4}  nhận khi ngưỡng .05/.1/.2/.3/.5:",[round(float((k>=t).mean()),3) for t in(.05,.1,.2,.3,.5)])
for nm,m in(("chè",y==0),("cây khác",y==1),("vật khác",y==2)): print(nm,int(m.sum()),[round(float((q[m]>=t).mean()),4) for t in(.05,.1,.2,.3,.5)])
