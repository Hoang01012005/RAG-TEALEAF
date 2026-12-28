# Kết quả bộ 60 câu niêm phong (mở ngày 27/12/2026, chạy đúng một lần trên mã đã đóng băng)

| | Chatbot cũ (Qwen3-VL 4B) | Chatbot mới (Qwen3.5 4B + bước đọc hiểu) |
|:---|:---|:---|
| Máy chấm | 39/60 | 52/60 |
| Đọc tay, cùng tiêu chuẩn | 36/60 | 50/60 |
| Mở đúng mục tài liệu | 67,3% | 90,0% |
| Thời gian trung vị | 4,05 s | 6,13 s |

Khác biệt giữa máy chấm và đọc tay:
- Cũ, máy cho đạt nhưng đọc tay là sai: t13 (kê thừa bệnh), t29 ("Có" trong khi đất mỏng hơn mức quy định), t32 ("Có" trong khi phải chờ 1 năm).
- Mới, máy cho đạt nhưng đọc tay là sai: t16 ("Có" khi chưa tới ngưỡng), t29 (chỉ trích nguyên văn, không kết luận), t41 (nói chưa được hái).
- Mới, máy chấm trượt nhưng đọc tay là đúng: t22.

Giới hạn: câu hỏi và đáp án do trợ lý AI tự soạn từ tài liệu, không phải câu của nông dân thật; người đọc tay cũng là trợ lý đã viết hệ thống.
Sau khi mở, bộ này đã được dùng để sửa lỗi tiếp nên không còn là bộ kiểm tra độc lập.

## Sau khi sửa tiếp các lỗi lộ ra (chỉ để kiểm tra hồi quy, chấm tự động)

| Bộ câu hỏi | Bản 26/12 (đã sửa 8 lỗi) | Bản 27/12 cuối | Trung vị |
|:---|:---|:---|:---|
| Bộ để dành 103 | 100 | 102 | 2,14 → 4,27 s |
| TeaBench 100 | 100 | 99 (q29, chỉ khác cách viết) | 1,92 → 4,87 s |
| Bộ phát triển 2 (118) | 115 | 115 (3 câu còn lại là câu chào, máy chấm sai loại) | 2,02 → 2,73 s |
| Đời thường, phát triển (40) | 24 | 39 (d24 đúng, khác cách viết) | |
| Đời thường, niêm phong (60), đã mở | 39 | 57 | |

Lưu ý: `cong_cu/oldscore.py` lấy mốc là lần chạy chính thức 26/12 trước khi sửa 8 lỗi (94/103), không phải bản cuối 26/12 (100/103).
