import sys,io,random,os,json,time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from huggingface_hub import HfFileSystem,HfApi
import pyarrow.parquet as pq
S=sys.argv[1]; fs=HfFileSystem(token=False)
A="Project-AgML/"; I="InriaXagriscienceFM/"
# tên, kho, tệp, số ảnh, số row group tối đa mỗi tệp
J=[("lathuoc",A+"medicinal_leaf_species_classification","raw/",900,12),("mit",I+"jackfruit_leaf_diseases_classification","data/",250,5),("camchanh",A+"citrus_fruit_leaf_disease_classification","data/",300,5),
("saurieng",A+"durian_disease_classification_vietnam","data/",250,5),("trau",I+"nagvel_betel_piper_betle_leaf_disease_classification","data/",200,4)]
import re
def job(j):
    n,repo,pat,want,mg=j; d=f"{S}/anh/{n}"; os.makedirs(d,exist_ok=True)
    if len(os.listdir(d))>=want*.8: return n,len(os.listdir(d)),"có sẵn"
    t=time.time(); rnd=random.Random(1)
    try:
        fl=[p for p in fs.find("datasets/"+repo) if p.endswith(".parquet") and re.match(pat.replace(".","\\."),p.split(repo+"/")[1])]
        per=want//max(1,len(fl))+1; k=0
        for p in sorted(fl):
            with fs.open(p,block_size=2**22) as h:
                f=pq.ParquetFile(h); names=f.schema_arrow.names; im="image" if "image" in names else "img" if "img" in names else names[0]
                lab=next((c for c in ("label","objects_x","labels") if c in names),None)
                g=f.num_row_groups; pick=sorted(set(int((i+.5)*g/min(mg,g)) for i in range(min(mg,g))))
                got=0
                for r in pick:
                    tb=f.read_row_group(r,columns=[im]+([lab] if lab else [])); ix=list(range(tb.num_rows)); rnd.shuffle(ix)
                    for i in ix[:per//len(pick)+1]:
                        x=Image.open(io.BytesIO(tb[im][i].as_py()["bytes"])).convert("RGB"); x.thumbnail((512,512))
                        x.save(f"{d}/{k:04d}_{tb[lab][i].as_py() if lab else 'x'}.jpg",quality=93); k+=1
        return n,k,f"{time.time()-t:.0f}s"
    except Exception as e: return n,len(os.listdir(d)),"LỖI "+str(e)[:150]
def sri():
    d=f"{S}/anh/caosu"; os.makedirs(d,exist_ok=True); fl=[p for p in fs.find("datasets/dffesalbon/rubber-tree-leaf-disease-ph-labeled") if p.lower().endswith((".jpg",".jpeg",".png"))]
    random.Random(1).shuffle(fl); fl=fl[:150]
    def one(a):
        i,p=a
        try: x=Image.open(io.BytesIO(fs.cat_file(p))).convert("RGB"); x.thumbnail((512,512)); x.save(f"{d}/{i:04d}_{p.split('/')[-2]}.jpg",quality=93)
        except Exception as e: pass
    list(ThreadPoolExecutor(6).map(one,enumerate(fl))); return "caosu",len(os.listdir(d)),"xong"
with ThreadPoolExecutor(6) as e:
    F=[e.submit(sri)]+[e.submit(job,j) for j in J]
    from concurrent.futures import as_completed
    for f in as_completed(F): print(*f.result(),flush=True)
