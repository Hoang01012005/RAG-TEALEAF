"""Đo tải đồng thời qua ĐÚNG hàm xử lý /chat (trong tiến trình, không qua mạng, không nạp mô hình ảnh).
   python load_test.py <code_dir> <teabench.json> <out.json> [số đợt]
   Mỗi mức 1/3/5/10 yêu cầu gửi cùng lúc, lặp lại vài đợt; hai phiên bản nhận cùng câu hỏi theo cùng thứ tự."""
import sys, os, json, time, asyncio, statistics as st
code, cases, out = sys.argv[1:4]; rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
out = os.path.abspath(out)
pool = [c["query"] for c in json.load(open(cases, encoding="utf-8-sig")) if 31 <= int(c["id"][1:]) <= 71]
os.environ["RAG_ANSWER_CACHE_SIZE"] = "0"; os.chdir(code); sys.path.insert(0, code)
import logging; logging.disable(logging.CRITICAL)
import main
from fastapi import HTTPException
from schemas import ChatRequest
main.rag_service.load()
async def ask(q):
    t = time.perf_counter()
    try:
        r = await main.chat_with_rag(ChatRequest(question=q, history=[], top_k=3, mode="hybrid", include_safety_chunks=True))
        return dict(q=q, ok=True, s=time.perf_counter() - t, provider=r.provider_used, kind=getattr(r, "answer_type", "answer"), err="")
    except HTTPException as e: return dict(q=q, ok=False, s=time.perf_counter() - t, provider="", err=f"{e.status_code} {str(e.detail)[:160]}")
    except Exception as e: return dict(q=q, ok=False, s=time.perf_counter() - t, provider="", err=f"{type(e).__name__} {str(e)[:160]}")
async def run():
    await ask(pool[-1]); res = {}; k = 0
    for n in (1, 3, 5, 10):
        rows, walls = [], []
        for _ in range(rounds):
            qs = [pool[(k + i) % len(pool)] for i in range(n)]; k += n
            t = time.perf_counter(); rows += await asyncio.gather(*map(ask, qs)); walls.append(time.perf_counter() - t)
        ok = [r["s"] for r in rows if r["ok"]]
        res[n] = dict(ok=len(ok), total=len(rows), mean=round(st.mean(ok), 2) if ok else None, max=round(max(ok), 2) if ok else None,
                      wall=round(st.mean(walls), 2), excerpt=sum(r.get("kind") == "excerpt" for r in rows), errors=sorted({r["err"] for r in rows if r["err"]}), rows=rows)
        print(n, {a: b for a, b in res[n].items() if a != "rows"}, flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
asyncio.run(run())
