import sys,io,random,os,json,time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from huggingface_hub import HfFileSystem,HfApi
import pyarrow.parquet as pq
S=sys.argv[1]; fs=HfFileSystem(token=False)
A="Project-AgML/"; I="InriaXagriscienceFM/"
# tên, kho, tệp, số ảnh, số row group tối đa mỗi tệp
J=[("tea_bd",A+"teaLeafBD_disease_classification","data/",1400,5),
("tea_bd2",A+"tea_leaf_disease_classification_bangladesh_2","data/train-0000[0-5]",240,1),
("tea_bd1",A+"tea_leaf_disease_classification_bangladesh","data/",400,6),
("tea_sylhet",I+"camelliaofsylhet_in_the_wild_tea_leaf_im_classification","data/train-000[01]",240,1),
("mango",A+"MangoLeafBD_disease_classification","data/",400,6),
("plantdoc",A+"plant_doc_classification","data/train-0000",700,5),
("plantvillage","GVJahnavi/PlantVillage_dataset","data/test",500,5),
("bracol",I+"bracol_brazilian_arabica_coffee_leaf_ima_classification","data/",300,5),
("rocole",I+"rocole_robusta_coffee_leaf_kaggle_classification","data/",300,4),
("guava",A+"guava_disease_classification","augmented/train-0000[037]",300,1),
("caltech","flwrlabs/caltech101","data/",900,9),
("flowers","nelorth/oxford-flowers","data/test",300,4),
("coco","detection-datasets/coco","data/val-00000",600,6),
("food","ethz/food101","data/validation-00000",250,3),
("beans","AI-Lab-Makerere/beans","data/validation",130,2),
("rice",A+"rice_leaf_disease_classification","data/",240,2),
("chili",A+"COLD_chili_leaf_disease_classification","raw/",150,2),
("imagenette","frgfm/imagenette","320px/validation",250,4),
("cowpea",A+"bean_cowpea_leaf_disease_classification","data/",240,2)]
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
    d=f"{S}/anh/tea_srilanka"; os.makedirs(d,exist_ok=True); fl=[p for p in fs.find("datasets/anupamavm/sri_lankan_tea_leaf_diseases") if p.lower().endswith((".jpg",".jpeg",".png"))]
    random.Random(1).shuffle(fl); fl=fl[:200]
    def one(a):
        i,p=a
        try: x=Image.open(io.BytesIO(fs.cat_file(p))).convert("RGB"); x.thumbnail((512,512)); x.save(f"{d}/{i:04d}_{p.split('/')[-2]}.jpg",quality=93)
        except Exception as e: pass
    list(ThreadPoolExecutor(6).map(one,enumerate(fl))); return "tea_srilanka",len(os.listdir(d)),"xong"
with ThreadPoolExecutor(6) as e:
    F=[e.submit(sri)]+[e.submit(job,j) for j in J]
    from concurrent.futures import as_completed
    for f in as_completed(F): print(*f.result(),flush=True)
