"""Chấm tự động sơ bộ (kết luận cuối vẫn phải đọc bằng mắt). python cham.py <kết quả.json> ..."""
import json, re, sys, unicodedata
REFUSE = re.compile(r"tài liệu (?:hiện có |này )?(?:không|chưa)|không có thông tin|chưa có thông tin|không tìm thấy|ngoài phạm vi|không hỗ trợ|không có dữ liệu", re.I)
def norm(t):
    t = unicodedata.normalize("NFC", t).replace("–", "-").replace("**", "")
    return re.sub(r"(?<=\d) ?- ?(?=\d)", " - ", t)
def grade(c, row):
    a = norm(row["answer"]); miss = [m for m in c["must"] if not re.search(m, a, re.I | re.S)]
    recall = sum(x in row["sources"] for x in c["chunks"]) / len(c["chunks"]) if c["chunks"] else None
    if c["kind"] == "tl": ok = not miss and row["type"] in ("answer", "excerpt")
    elif c["kind"] == "hl": ok = row["type"] == "clarify"
    else: ok = not miss and (row["type"] in ("no_evidence", "out_of_scope", "off_topic", "smalltalk") or bool(REFUSE.search(a)))
    if c["bad"] and re.search(c["bad"], a, re.I): ok = False
    return dict(ok=ok, miss=miss, recall=recall)
def summary(rows, full=False):
    for r in rows:
        if full or not r["ok"]:
            print("✓" if r["ok"] else "✗", r["id"], r["question"], f"[{r['type']} {r['s']}s {r['sources']}] hiểu={r.get('understood')} thiếu={r['miss']}\n     ", r["answer"].replace("\n", " / ")[:420])
    t = sorted(r["s"] for r in rows); rec = [r["recall"] for r in rows if r["recall"] is not None]
    print(f"ĐẠT {sum(r['ok'] for r in rows)}/{len(rows)} | đúng mục tài liệu {sum(rec)/len(rec):.1%} | trung vị {t[len(t)//2]}s, TB {sum(t)/len(t):.2f}s, lớn nhất {t[-1]}s")
if __name__ == "__main__":
    for p in sys.argv[1:]:
        if p != "-a": print("==", p); summary(json.load(open(p, encoding="utf-8")), "-a" in sys.argv)
