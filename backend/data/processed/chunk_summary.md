# Tổng hợp kết quả Chunking dữ liệu RAG Chè Xanh (Đủ 7/7 lớp Vision)

## 1. Thống kê tổng quan
- **Tổng số chunks:** `41`
- **Độ dài ký tự (chars):** Min `141` · Median `627` · Max `2629`
- **Độ dài từ (words):** Min `32` · Median `147` · Max `577`
- **Phân bố theo topic:** `{"cultivation": 15, "care_prevention": 6, "pest": 6, "disease": 7, "pesticide_safety": 4, "processing": 3}`

## 2. Bảng ánh xạ 7/7 lớp Vision (`config.py`) + lớp Assam mở rộng
| Class ID | Tên lớp Vision | Tên tiếng Việt | Chunk IDs ánh xạ | Nguồn |
| :---: | :--- | :--- | :--- | :--- |
| **0** | `Tea algal leaf spot` | Bệnh đốm rong (tảo) lá chè | `supp_01_benh_dom_rong` | `bo_sung_dom_rong.md` |
| **1** | `Brown Blight` | Bệnh thối nâu lá chè | `p3_10_benh_dom_nau` | `ttr21_che_2013.pdf` |
| **2** | `Gray Blight` | Bệnh chấm xám lá chè | `p3_09_benh_cham_xam` | `ttr21_che_2013.pdf` |
| **3** | `Helopeltis` | Bọ xít muỗi hại chè | `p3_03_bo_xit_muoi` | `ttr21_che_2013.pdf` |
| **4** | `Red spider` | Nhện đỏ hại chè | `p3_04_nhen_do_nau` | `ttr21_che_2013.pdf` |
| **5** | `Green mirid bug` | Bọ xít xanh / Bọ cánh tơ hại chè | `p3_01_ray_xanh`, `p3_02_bo_canh_to` | `ttr21_che_2013.pdf` |
| **6** | `Healthy leaf` | Lá chè khỏe mạnh | `pii_01_don_che`, `pii_02_hai_che_kinh_doanh`, `pii_03_bon_phan_cho_che_kinh_doanh`, `pii_04_tu_goc_va_ep_xanh`, `pii_05_quan_ly_co_dai`, `pii_06_tuoi_nuoc_cho_che` | `ttr21_che_2013.pdf` |
| *Assam* | `Blister_Blight` | Bệnh phồng lá chè | `p3_07_benh_phong_la` | `ttr21_che_2013.pdf` |

## 3. Cảnh báo hoạt chất/thuốc BVTV cũ (tài liệu 2013)
| Chunk ID | Mục | Hóa chất cũ phát hiện |
| :--- | :--- | :--- |
| `p3_11_benh_dan_cao` | 11. Bệnh dán cao (nấm cao) hại chè (Septobasidium theae Boedijn & B.A. Steinm) | Carbendazim |
| `p3_12_benh_kho_canh` | 12. Bệnh khô cành chè (Physalospora neglecta Petch; giai đoạn Imperfecta (không hoàn chỉnh): Marcophoma theicola Petch) | Benlate / Benomyl |

## 4. Danh sách toàn bộ Chunks
| # | Chunk ID | Topic | Pages | Chars | Words | BVTV | Preview |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `pi_01_chon_dat_trong_che` | `cultivation` | 9 | 273 | 65 | No | - Chọn vùng sản xuất chè thuộc vùng đã được quy hoạch.... |
| 2 | `pi_02_thiet_ke_he_thong_duong_doi_che` | `cultivation` | 9 | 552 | 123 | No | - Đường trục: Nối khu chè với khu khác mặt đường rộng 4 - 5m.... |
| 3 | `pi_03_thiet_ke_hang_che_va_dao_ho` | `cultivation` | 10,11 | 598 | 139 | No | a) Đối với trồng chè tập trung... |
| 4 | `pi_04_lam_dat_va_trong_cay_phan_xanh` | `cultivation` | 11,12,13 | 1297 | 315 | No | a) Làm đất... |
| 5 | `pi_05_bon_phan_lot_truoc_khi_trong_che` | `cultivation` | 13 | 355 | 81 | No | - Phân hữu cơ:... |
| 6 | `pi_06_giong_che_va_mat_do_trong` | `cultivation` | 14 | 465 | 103 | No | - Vùng đất có độ cao < 500m sử dụng các giống như: Kim Tuyên, Phúc Vân Tiên, Hùng Đỉnh Bạc... |
| 7 | `pi_07_thoi_vu_trong_che` | `cultivation` | 15,16 | 254 | 63 | No | a) Miền Bắc... |
| 8 | `pi_08_tieu_chuan_cay_giong` | `cultivation` | 16 | 211 | 50 | No | - Cây giống phải được ươm trong bầu, cây khỏe mạnh không bị sâu bệnh.... |
| 9 | `pi_09_ky_thuat_trong` | `cultivation` | 17 | 366 | 86 | No | - Bổ hốc theo hàng chè rộng 20cm, sâu 20 - 25cm; khoảng cách giữa các hốc theo mật độ qui ... |
| 10 | `pi_10_tu_goc_cho_che_moi_trong` | `cultivation` | 17 | 192 | 45 | No | - Sau trồng tủ cỏ, rơm rạ, rác, guột (tế) theo hàng chè.... |
| 11 | `pi_11_trong_dam` | `cultivation` | 18 | 309 | 70 | No | - Dự phòng 10% số cây giống cùng loại cho trồng dặm.... |
| 12 | `pi_12_lam_co_pha_vang` | `cultivation` | 19 | 218 | 51 | No | - Thường xuyên kiểm tra nương chè không để cỏ dại phát sinh, có thể kết hợp cơ giới và thủ... |
| 13 | `pi_13_don_che_kien_thiet_co_ban` | `cultivation` | 19,20 | 537 | 133 | No | - Thời vụ: Tháng 12 đến tháng 1 năm sau (nếu trời rét quá, đốn muộn lại).... |
| 14 | `pi_14_hai_che_kien_thiet_co_ban` | `cultivation` | 20 | 360 | 95 | No | - Hái tạo hình:... |
| 15 | `pi_15_bon_phan_cho_che_kien_thiet_co_ban` | `cultivation` | 21 | 1066 | 312 | No | a) Lượng phân bón và thời gian bón... |
| 16 | `pii_01_don_che` | `care_prevention` | 23 | 860 | 197 | No | - Đốn phớt:... |
| 17 | `pii_02_hai_che_kinh_doanh` | `care_prevention` | 24,25 | 627 | 148 | No | a) Hái bằng tay Hái kỹ theo lứa. Khi nương chè có 70% số búp đủ tiêu chuẩn tiến hành hái h... |
| 18 | `pii_03_bon_phan_cho_che_kinh_doanh` | `care_prevention` | 25,26 | 764 | 174 | No | a) Phân chuồng hoai mục... |
| 19 | `pii_04_tu_goc_va_ep_xanh` | `care_prevention` | 26 | 355 | 83 | No | - Nguyên liệu tủ gốc: Rơm, rạ, cây phân xanh, guột, cỏ khô…... |
| 20 | `pii_05_quan_ly_co_dai` | `care_prevention` | 27 | 141 | 32 | No | Thường xuyên theo dõi kiểm tra, xử lý diệt sạch cỏ dại xung quanh gốc.... |
| 21 | `pii_06_tuoi_nuoc_cho_che` | `care_prevention` | 27,28 | 419 | 93 | No | - Tùy điều kiện của từng người sản xuất mà lựa chọn các phương pháp tưới phù hợp.... |
| 22 | `p3_01_ray_xanh` | `pest` | 29 | 609 | 127 | Yes | - Rầy non và trưởng thành chích hút dịch cây dọc 2 bên gân chính, phụ lá non, đọt non, gây... |
| 23 | `p3_02_bo_canh_to` | `pest` | 30 | 873 | 187 | Yes | - Bọ non và trưởng thành giũa hút dịch cây trên cọng búp, mặt sau lá non, trên tôm chè, ch... |
| 24 | `p3_03_bo_xit_muoi` | `pest` | 31 | 803 | 167 | Yes | - Bọ xít muỗi non và trưởng thành chích hút dịch cây trên các lá chè còn non, tạo thành cá... |
| 25 | `p3_04_nhen_do_nau` | `pest` | 32 | 988 | 216 | Yes | - Nhện non và trưởng thành sống ở 2 mặt lá, chích hút dịch cây dọc hai bên gân chính các l... |
| 26 | `p3_05_sau_chum` | `pest` | 33 | 474 | 102 | Yes | - Sâu chùm luôn sống quần tụ 5 - 7 con tạo thành từng chùm sâu.... |
| 27 | `p3_06_sau_rom` | `pest` | 34 | 723 | 165 | Yes | - Sâu róm thường tập trung ăn lá bánh tẻ và lá già, ít ăn lá non, nhưng khi ăn lá non chún... |
| 28 | `p3_07_benh_phong_la` | `disease` | 34,35 | 769 | 163 | Yes | - Bệnh hại lá non, cành non, vết bệnh phần lớn ở mép lá; vết bệnh phồng lên ở mặt trên lá ... |
| 29 | `p3_08_benh_thoi_bup` | `disease` | 35,36 | 699 | 147 | Yes | - Bệnh thường gây hại ở lá non, cuống lá và cành non; vết bệnh lúc đầu bằng đầu kim có màu... |
| 30 | `p3_09_benh_cham_xam` | `disease` | 36 | 849 | 181 | Yes | - Vết bệnh đầu tiên là chấm nhỏ màu xám nâu, thường xuất hiện ở mép, đầu lá, đôi khi ở giữ... |
| 31 | `p3_10_benh_dom_nau` | `disease` | 37 | 928 | 203 | Yes | - Bệnh gây các vết chết khô hình tròn hoặc gần tròn trên lá, cành và quả… Trên lá, vết bện... |
| 32 | `p3_11_benh_dan_cao` | `disease` | 38 | 1162 | 254 | Yes | - Bệnh xâm nhiễm gây hại các cành chè già và các cành chè đã trưởng thành. Các cành bị nấm... |
| 33 | `p3_12_benh_kho_canh` | `disease` | 38,39 | 1241 | 264 | Yes | - Thời kỳ đầu, lá chè mất đi độ bóng, lá hơi cụp xuống, dần dần chuyển sang màu xanh nhạt,... |
| 34 | `p4_01_khai_niem_cach_ly` | `pesticide_safety` | 40 | 713 | 162 | Yes | 1. Khái niệm... |
| 35 | `p4_02_phan_nhom_dang_thuoc` | `pesticide_safety` | 40,41 | 487 | 112 | Yes | 3. Nhóm thuốc nước... |
| 36 | `p4_03_phan_loai_do_doc` | `pesticide_safety` | 41 | 456 | 110 | Yes | * Nhóm I - Rất độc... |
| 37 | `p4_04_nguyen_tac_4_dung` | `pesticide_safety` | 41,42 | 1242 | 282 | Yes | - Không dùng thuốc cấm sử dụng trên chè.... |
| 38 | `pv_01_tieu_chuan_che_bup_tuoi_va_cach_bao_quan` | `processing` | 43 | 727 | 164 | No | * Thu hái chè búp:... |
| 39 | `pv_02_che_bien_che_xanh_part1` | `processing` | 43,44,45,46 | 1545 | 368 | No | * Nơi chế biến:... |
| 40 | `pv_02_che_bien_che_xanh_part2` | `processing` | 43,44,45,46 | 920 | 218 | No | * Sao khô bằng thùng quay:... |
| 41 | `supp_01_benh_dom_rong` | `disease` | Supp | 2629 | 577 | Yes | ## Triệu chứng và tác hại... |
