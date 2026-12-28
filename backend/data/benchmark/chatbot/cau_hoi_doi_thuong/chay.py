"""python chay.py <thư mục mã> <bộ đề.json> <kết quả.json> [im]  - chạy bộ câu đời thường qua đúng hàm trả lời của chatbot.
Thêm "im" để không in câu trả lời (dùng cho bộ niêm phong)."""
import json, os, sys, time, pathlib, logging
from concurrent.futures import ThreadPoolExecutor
code, cases, out = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8")), pathlib.Path(sys.argv[3]).resolve()
quiet = "im" in sys.argv[4:]
sys.path.insert(0, str(pathlib.Path(__file__).parent)); from cham import grade, summary
os.chdir(code); sys.path.insert(0, code); logging.disable(logging.WARNING)
from rag.generator import rag_service
rag_service.load()
def run(c):
    t = time.perf_counter()
    try: r = rag_service.generate_answer(c["question"], history=c.get("history"))
    except Exception as e: r = dict(answer=f"LỖI {type(e).__name__}: {e}", answer_type="error", sources=[])
    row = dict(id=c["id"], question=c["question"], answer=r["answer"], type=r["answer_type"], provider=r.get("provider_used"),
               sources=[s["chunk_id"] for s in r["sources"]], understood=r.get("understood_as"), s=round(time.perf_counter() - t, 2))
    row.update(grade(c, row)); return row
with ThreadPoolExecutor(2) as ex: rows = list(ex.map(run, cases))
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
if quiet: print("đã chạy", len(rows), "câu, chưa mở xem")
else: summary(rows)
