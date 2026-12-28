import sys; from hoc2 import *
C=float(sys.argv[2]); P=np.zeros((len(src),3))
from concurrent.futures import ThreadPoolExecutor
def one(s): b=tr&(src==s); P[b]=p(fit(tr&(src!=s),C),D["bio"][b])
list(ThreadPoolExecutor(4).map(one,sorted(set(src[tr]))))
print("LOSO AUC",round(roc_auc_score(y[tr]==0,P[tr,0]),4),"chỉ cây",round(roc_auc_score(y[tr&(y<2)]==0,P[tr&(y<2),0]),4))
q=P[:,0]; ths=[.02,.05,.1,.2,.3,.5]
for s in sorted(set(src[tr])): print(f"  {s:13}",[round(float((q[tr&(src==s)]>=t).mean()),2) for t in ths],"vật khác>.5:",round(float((P[tr&(src==s),2]>.5).mean()),2))
np.savez(S+"/chot.npz",P=P); M=fit(tr,C); R=p(M,D["bio"][test]); np.savez(S+f"/test_{C}.npz",R=R,src=src[test],y=y[test],files=D["files"][test])
print("đã lưu điểm phần kiểm tra (chưa xem)")
