import sys,glob,os,random,time,numpy as np,torch,timm
from PIL import Image
from torchvision import transforms as T, models
S,part,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); torch.set_num_threads(5); random.seed(0); torch.manual_seed(0)
fl=sorted(glob.glob(S+"/anh/*/*.jpg")); r=random.Random(2)
for d in sorted(glob.glob("D:/Downloads/my_key/tea_leaf_dataset/*")): fl+=r.sample(sorted(glob.glob(d+"/*.jpg")),110)
fl=[f.replace("\\","/") for f in fl][part::n]
norm=T.Normalize([.485,.456,.406],[.229,.224,.225]); base=T.Compose([T.Resize((224,224)),T.ToTensor(),norm])
aug=T.Compose([T.RandomResizedCrop((224,224),scale=(.45,1),ratio=(.7,1.4)),T.RandomHorizontalFlip(),T.RandomRotation(25,expand=False,fill=128),T.ColorJitter(.35,.35,.35,.04),T.ToTensor(),norm])
dino=timm.create_model("vit_small_patch14_dinov2.lvd142m",pretrained=False,num_classes=0,img_size=224,dynamic_img_size=True); 
from safetensors.torch import load_file
sd=load_file(S+"/dino/model.safetensors"); 
from timm.models.vision_transformer import checkpoint_filter_fn
print(dino.load_state_dict(checkpoint_filter_fn(sd,dino),strict=False)); dino.eval()
sys.path.insert(0,"D:/Downloads/machinelearning/backend"); os.chdir("D:/Downloads/machinelearning/backend")
import logging; logging.disable(40); from model_loader import _load_state_dict_from_path,_build_architecture; from pathlib import Path
rn=_build_architecture("resnet50",7); rn.load_state_dict(_load_state_dict_from_path(Path("best_resnet50").resolve(),torch.device("cpu"))); rn.eval(); fc=rn.fc; rn.fc=torch.nn.Identity()
def df(x): t=dino.forward_features(x); return torch.cat([t[:,0],t[:,1:].mean(1)],1)
out={k:[] for k in("dino","dino_aug","res","prob")}; t0=time.time()
with torch.inference_mode():
    for i in range(0,len(fl),32):
        im=[Image.open(f).convert("RGB") for f in fl[i:i+32]]; x=torch.stack([base(a) for a in im]); y=torch.stack([aug(a) for a in im])
        out["dino"].append(df(x)); out["dino_aug"].append(df(y)); h=rn(x); out["res"].append(h); out["prob"].append(fc(h).softmax(1))
        if i==0: print(len(fl),"ảnh; ước tính %.0fs"%((time.time()-t0)*len(fl)/32),flush=True)
np.savez(f"{S}/f{part}.npz",files=np.array(fl),**{k:torch.cat(v).numpy() for k,v in out.items()}); print("xong %.0fs"%(time.time()-t0))
