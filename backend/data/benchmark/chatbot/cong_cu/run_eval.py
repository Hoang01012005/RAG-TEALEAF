"""Chạy một bộ câu hỏi qua ĐÚNG hàm xử lý /chat của một phiên bản mã nguồn (không nạp mô hình CV).
   python run_eval.py <code_dir> <cases.json> <out.jsonl> <old|new> [id1,id2,...]
   Chạy tuần tự, ghi từng dòng, chạy lại thì bỏ qua câu đã có."""
import sys, os, json, time, asyncio, pathlib
code, cases, out, ver = sys.argv[1:5]; only = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else None
cases = json.load(open(cases, encoding="utf-8-sig")); out = pathlib.Path(out).resolve()
os.chdir(code); sys.path.insert(0, code)
import logging; logging.disable(logging.WARNING)
import main
from fastapi import HTTPException
from schemas import ChatRequest
main.rag_service.load()
done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
def payload(c):
    p = dict(question=c["query"], history=c.get("history") or [], top_k=3, mode="hybrid", include_safety_chunks=True)
    if c.get("class_id") is not None:
        p["class_id"] = c["class_id"]
        # bản cũ: đúng như giao diện cũ gửi (lọc cứng khi có nhãn ảnh)
        p["strict_class_filter"] = (ver == "old")
        if ver == "new" and c.get("cv"): p["diagnosis"] = c["cv"]
    return p
t_all = time.time()
for c in cases:
    if c["id"] in done or (only and c["id"] not in only): continue
    t = time.perf_counter(); err = ""; r = {}
    try: r = asyncio.run(main.chat_with_rag(ChatRequest(**payload(c)))).model_dump()
    except HTTPException as e: err = f"HTTP {e.status_code}: {e.detail}"
    except Exception as e: err = f"{type(e).__name__}: {e}"
    s = round(time.perf_counter() - t, 2)
    row = dict(id=c["id"], query=c["query"], seconds=s, error=err, answer=r.get("answer", ""), sources=[x["chunk_id"] for x in r.get("sources", [])],
               evidence=r.get("evidence_sufficient"), provider=r.get("provider_used"), warnings=r.get("deprecated_chemical_warnings"),
               extra={k: v for k, v in r.items() if k not in ("answer", "sources", "evidence_sufficient", "provider_used", "deprecated_chemical_warnings")})
    with open(out, "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(c["id"], s, err or row["provider"], len(row["answer"]), flush=True)
print("XONG", round(time.time() - t_all, 1), "s", flush=True)
