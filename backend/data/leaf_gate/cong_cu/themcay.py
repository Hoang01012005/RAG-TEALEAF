import sys,os,io,tarfile,random,time
from huggingface_hub import HfFileSystem
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
S=sys.argv[1]; fs=HfFileSystem(token=False); p=[x for x in fs.find("datasets/kakasher/house-plant-species") if x.endswith(".tar")][0]; n=fs.info(p)["size"]
d=S+"/anh/caycanh"; os.makedirs(d,exist_ok=True); M=6*2**20
def one(i):
    a=int(n*(i+.5)/36); b=fs.cat_file(p,a,min(n,a+M)); j=b.find(b"ustar"); k=0; out=[]
    o=-1
    # tìm đầu tệp trong tar: chữ ký "ustar" nằm ở byte 257 của khối 512
    while (j:=b.find(b"ustar",j))!=-1 and k<12:
        s=j-257; j+=5
        if s<0: continue
        try: sz=int(b[s+124:s+135].strip(b"\0 ") or b"0",8); name=b[s:s+100].split(b"\0")[0].decode("utf8","ignore")
        except ValueError: continue
        if sz<3000 or s+512+sz>len(b): continue
        try: x=Image.open(io.BytesIO(b[s+512:s+512+sz])).convert("RGB")
        except Exception: continue
        x.thumbnail((512,512)); sp=os.path.basename(os.path.dirname(name)) or "x"; x.save(f"{d}/{i:02d}{k:02d}_{''.join(c for c in sp if c.isalnum())[:25]}.jpg",quality=93); k+=1; j=s+512+sz
    return k
t=time.time(); print(sum(ThreadPoolExecutor(5).map(one,range(36))),"ảnh %.0fs"%(time.time()-t)); print(sorted({f.split("_",1)[1][:-4] for f in os.listdir(d)}))
