# Cổng kiểm tra ảnh lá chè

Mô hình phân loại bệnh chỉ biết 7 nhãn nên ảnh gì cũng bị gán một nhãn. Đo trước khi có cổng: 20/20 ảnh lá đậu đũa, 14/20 lá cà phê, 10/20 lá đậu, 7/20 món ăn được trả về ở mức "tự tin" (từ 65%). Vì vậy tăng ngưỡng tin cậy không giải quyết được.

## Cách làm
1. Ảnh gần như trơn một màu thì từ chối.
2. DINOv2-small (đóng băng, `dinov2_small.safetensors`, Apache-2.0) tạo đặc trưng 768 chiều; một lớp tuyến tính (`head.npz`) chia ba nhóm: lá chè, cây khác, vật khác.
3. Điểm lá chè < 0,15: từ chối. Từ 0,15 đến 0,5: vẫn phân loại nhưng cảnh báo. Từ 0,5: nhận.

## Dữ liệu (10.693 ảnh, lấy mẫu từ các bộ công khai)
- Lá chè 3.166 ảnh, 6 nguồn, gồm teaLeafBD (bộ đã huấn luyện mô hình bệnh).
- Cây khác 5.521 ảnh: cà phê, xoài, mít, cam chanh, sầu riêng, trầu không, cao su, ổi, ớt, đậu, lúa, cây cảnh, hoa, PlantVillage, PlantDoc, lá thuốc.
- Vật khác 2.006 ảnh: COCO, Caltech-101, Food-101, Imagenette.

## Kết quả
**Nguồn chưa từng học** (bản thử nghiệm không học các nguồn này, ngưỡng 0,15):
| Nhóm | Bị từ chối |
|:--|:--|
| Lá chè tea_bd2 (252 ảnh, chụp ngoài vườn) | 4,0% (từ chối nhầm) |
| Lá chè Sri Lanka (200 ảnh) | 0,5% (từ chối nhầm) |
| Vật khác (504 ảnh) | 99,8% |
| Lá và quả của loài cây chưa học (1.764 ảnh) | 77,0% |

Mốc 0,05/0,5 được chọn trên phần học. Sau khi xem phần kiểm tra, mốc từ chối được nâng lên 0,15, nên bảng này hơi lạc quan.

**Bản đang dùng** học tất cả các nguồn, kiểm tra chéo 5 phần (ảnh cùng nguồn với ảnh học, nên cũng lạc quan):
nhận 98,7% lá chè không cảnh báo; chỉ 1,7% ảnh cây khác và 0% vật khác được nhận mà không có cảnh báo.

## Giới hạn
Lá của loài cây chưa học mà rất giống chè vẫn có thể lọt. Chưa có ảnh lá chè chụp ở Việt Nam để kiểm tra.
Nếu lá chè thật bị từ chối, hạ `LEAF_GATE_THRESHOLD` (ví dụ 0.05). Tắt cổng: `LEAF_GATE_ENABLED=false`.
Mã huấn luyện nằm trong `cong_cu/` (chạy lại cần tải ảnh, đường dẫn trong mã phải sửa cho máy mới).
