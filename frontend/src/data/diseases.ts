import type { DiseasePrediction } from '@/types';

/** Phần mô tả cố định của một lớp bệnh, không kèm kết quả của ảnh cụ thể. */
export type DiseaseInfo = Pick<
  DiseasePrediction,
  | 'diseaseId'
  | 'diseaseName'
  | 'scientificName'
  | 'isHealthy'
  | 'severity'
  | 'description'
  | 'symptoms'
  | 'causes'
  | 'treatment'
  | 'prevention'
> & { classId: number };

/** 7 lớp của bộ ảnh huấn luyện, thứ tự theo class_id trong backend/config.py. */
export const DISEASES: DiseaseInfo[] = [
  {
    classId: 0,
    diseaseId: 'tea-algal-leaf-spot',
    diseaseName: 'Bệnh đốm rong (tảo) lá chè',
    scientificName: 'Cephaleuros virescens',
    isHealthy: false,
    severity: 'medium',
    description:
      'Bệnh do loài tảo ký sinh Cephaleuros virescens gây ra trên lá bánh tẻ, lá già và đôi khi trên cành non hóa gỗ. Đốm bệnh có lớp nhung mịn màu cam nâu hoặc xanh xám hình tròn, làm giảm quang hợp của cây chè.',
    symptoms: [
      'Trên mặt trên lá xuất hiện các đốm tròn hoặc hơi bầu dục, đường kính 3–10 mm, mép hơi gồ nhẹ',
      'Bề mặt đốm có lớp nhung mịn màu xanh xám, sau chuyển vàng cam, nâu cam hoặc nâu đỏ gỉ sắt',
      'Khi già hoặc khô, vết bệnh chuyển màu xám trắng và để lại vết sẹo hoại tử',
      'Bệnh nặng khiến nhiều đốm liên kết thành mảng lớn, lá vàng và rụng sớm',
    ],
    causes: [
      'Tảo Cephaleuros virescens phát triển mạnh trong điều kiện nóng ẩm, mưa nhiều, sương mù kéo dài',
      'Vườn chè trồng dày, tán rậm rạp, che bóng quá mức và thoát nước kém',
      'Cây suy yếu do thiếu dinh dưỡng hoặc ít được đốn tỉa tạo tán thông thoáng',
    ],
    treatment: [
      'Cắt tỉa cành nhánh rậm rạp, thu gom và tiêu hủy lá bị bệnh nặng để giảm nguồn lây lan',
      'Cải thiện thoát nước trong vườn, tăng cường thông thoáng và ánh sáng xuyên tán',
      'Phun các thuốc gốc đồng được phép sử dụng trên chè theo đúng liều lượng và thời gian cách ly',
      'Bón phân cân đối NPK kết hợp phân hữu cơ giúp cây phục hồi sức đề kháng',
    ],
    prevention: [
      'Đốn tỉa tạo tán định kỳ sau thu hoạch, không để nương chè quá rậm và ẩm thấp',
      'Làm sạch cỏ dại và khơi thông rãnh thoát nước trước mùa mưa',
      'Kiểm tra mặt trên các tầng lá bánh tẻ thường xuyên để xử lý sớm khi mới xuất hiện đốm lẻ tẻ',
    ],
  },
  {
    classId: 1,
    diseaseId: 'brown-blight',
    diseaseName: 'Bệnh thối nâu lá chè',
    scientificName: 'Colletotrichum camelliae',
    isHealthy: false,
    severity: 'medium',
    description:
      'Bệnh do nấm Colletotrichum camelliae gây ra, thường xuất hiện trên lá bánh tẻ và lá già. Vết bệnh màu nâu loang dần từ mép lá hoặc chóp lá vào trong phiến lá, có viền nâu thẫm rõ.',
    symptoms: [
      'Vết bệnh ban đầu nhỏ, màu nâu sẫm, sau lan rộng thành mảng nâu không đều từ mép hoặc chóp lá',
      'Ranh giới giữa phần bệnh và phần mô lá khỏe có viền nâu đậm, đôi khi kèm quầng vàng nhạt',
      'Trên vết bệnh cũ có các chấm đen nhỏ li ti (ổ bào tử nấm)',
      'Lá nhiễm nặng bị khô giòn ở mép và rụng sớm, làm suy giảm tán chè',
    ],
    causes: [
      'Nấm Colletotrichum camelliae tồn tại trên lá bệnh cũ và tàn dư thực vật trong vườn',
      'Thời tiết ẩm ướt kéo dài, mưa nhiều, độ ẩm không khí cao tạo điều kiện bào tử phát tán',
      'Vườn chè thiếu kali, bón thừa đạm hoặc lá bị tổn thương cơ giới khi thu hái',
    ],
    treatment: [
      'Thu gom lá bệnh rụng và tỉa bỏ lá nhiễm nặng đem ra khỏi nương chè tiêu hủy',
      'Phun thuốc trừ nấm được phép sử dụng trên cây chè theo khuyến cáo kỹ thuật, tuân thủ thời gian cách ly',
      'Giảm bón phân đạm đơn, bổ sung kali và phân hữu cơ hoai mục để tăng độ dày mô lá',
    ],
    prevention: [
      'Thu hái đúng lứa, tránh làm dập nát lá bánh tẻ và tán chè',
      'Đốn chè hợp lý tạo tán thông thoáng giúp mặt lá nhanh khô sau mưa',
      'Vệ sinh vườn sạch sẽ sau mỗi vụ và cân đối dinh dưỡng NPK',
    ],
  },
  {
    classId: 2,
    diseaseId: 'gray-blight',
    diseaseName: 'Bệnh chấm xám lá chè',
    scientificName: 'Pestalotiopsis theae',
    isHealthy: false,
    severity: 'medium',
    description:
      'Bệnh do nấm Pestalotiopsis theae gây ra, thường phát triển trên lá bánh tẻ và lá già. Đặc trưng là các đốm màu xám tro có viền nâu đậm, vòng tròn đồng tâm và các chấm đen li ti trên bề mặt.',
    symptoms: [
      'Xuất hiện chấm nhỏ màu xám nâu ở mép, đầu lá hoặc giữa phiến lá rồi lan rộng',
      'Phần giữa vết bệnh chuyển màu xám tro, xung quanh có viền nâu đậm và các vòng đồng tâm',
      'Quan sát kỹ trên nền xám thấy nhiều chấm đen nhỏ sắp xếp thành vòng (ổ bào tử nấm)',
      'Bệnh nặng khiến nhiều mảng lá khô cháy, làm rụng lá hàng loạt',
    ],
    causes: [
      'Nấm Pestalotiopsis theae xâm nhập mạnh qua vết thương do thu hái, sâu hại hoặc nắng cháy',
      'Thời tiết nóng ẩm xen kẽ mưa gió kéo dài làm bào tử nấm phát tán nhanh',
      'Cây chè suy kiệt do đất nghèo dinh dưỡng, hạn hán hoặc úng nước cục bộ',
    ],
    treatment: [
      'Ngắt bỏ và tiêu hủy các lá nhiễm bệnh nặng để hạn chế nguồn bào tử lây sang lá khỏe',
      'Sử dụng thuốc bảo vệ thực vật đặc trị nấm theo danh mục được phép dùng trên chè và đúng nguyên tắc 4 đúng',
      'Chăm sóc phục hồi bộ rễ, tủ gốc giữ ẩm mùa khô và thoát nước mùa mưa',
    ],
    prevention: [
      'Hạn chế hái quá sát hoặc gây xây xát lá non, vệ sinh dụng cụ hái chè',
      'Tăng cường phân hữu cơ và kali, tránh để cây thiếu nước hoặc suy dinh dưỡng kéo dài',
      'Kiểm soát tốt sâu ăn lá và côn trùng chích hút để giảm vết thương hở trên lá',
    ],
  },
  {
    classId: 3,
    diseaseId: 'helopeltis',
    diseaseName: 'Bọ xít muỗi hại chè',
    scientificName: 'Helopeltis theivora',
    isHealthy: false,
    severity: 'high',
    description:
      'Gây hại bởi bọ xít muỗi Helopeltis theivora. Cả bọ non và trưởng thành chích hút nhựa ở búp non, lá non và cuống non; vết chích ban đầu úng nước sau chuyển nâu đen khô cứng làm hỏng búp thu hoạch.',
    symptoms: [
      'Trên lá non và tôm chè xuất hiện nhiều đốm chấm nhỏ úng nước, sau vài giờ chuyển màu nâu đen',
      'Vết chích nhiều khiến lá non nhăn nhúm, biến dạng, thủng rách hoặc cháy đen',
      'Búp non bị chích nặng dừng phát triển, khô đen và chết chồi',
      'Thường gây hại nặng ở các nương chè râm mát, gần bìa rừng hoặc vào sáng sớm/chiều mát',
    ],
    causes: [
      'Bọ xít muỗi hoạt động mạnh vào sáng sớm, chiều tối hoặc ngày râm mát nhiều sương mù',
      'Nương chè có nhiều cây che bóng rậm, cỏ dại dày tạo nơi trú ẩn cho bọ xít muỗi',
      'Thu hoạch không đồng loạt khiến búp non có mặt liên tục làm nguồn thức ăn cho sâu hại',
    ],
    treatment: [
      'Thu hái triệt để các búp chè đủ tiêu chuẩn và tỉa bỏ búp bị chích hỏng',
      'Phun thuốc trừ sâu chích hút có trong danh mục được phép sử dụng trên chè vào lúc sáng sớm hoặc chiều mát khi bọ hoạt động mạnh',
      'Tuân thủ nghiêm thời gian cách ly an toàn trước khi thu hái lứa búp tiếp theo',
    ],
    prevention: [
      'Tỉa thưa cây che bóng hợp lý, phát quang bụi rậm và cỏ dại quanh nương chè',
      'Thăm vườn định kỳ, phát hiện sớm ổ bọ non mới nở để xử lý khoanh vùng kịp thời',
      'Bảo vệ thiên địch tự nhiên như nhện bắt mồi và bọ rùa trên nương chè',
    ],
  },
  {
    classId: 4,
    diseaseId: 'red-spider',
    diseaseName: 'Nhện đỏ hại chè',
    scientificName: 'Oligonychus coffeae',
    isHealthy: false,
    severity: 'high',
    description:
      'Nhện đỏ nâu Oligonychus coffeae sống ở hai mặt lá (chủ yếu mặt trên dọc gân chính), chích hút dịch tế bào diệp lục khiến lá chuyển màu nâu đồng, khô ráp và dễ rụng.',
    symptoms: [
      'Mặt trên lá bánh tẻ và lá già xuất hiện nhiều chấm trắng li ti dọc theo hai bên gân chính',
      'Khi mật độ cao, toàn bộ mặt lá chuyển màu nâu đỏ đồng, phủ bụi mịn và tơ nhện mảnh',
      'Lá trở nên khô ráp, giòn, mất khả năng quang hợp và rụng sớm',
      'Búp chè mới mọc nhỏ, còi cọc, sụt giảm năng suất rõ rệt trong mùa khô nóng',
    ],
    causes: [
      'Thời tiết nắng nóng, khô hanh kéo dài (ít mưa) rất thuận lợi cho nhện đỏ sinh sản nhanh',
      'Lạm dụng thuốc trừ sâu phổ rộng tiêu diệt các loài thiên địch ăn nhện đỏ',
      'Vườn chè ven đường bụi bẩn hoặc thiếu nước tưới bổ sung vào mùa khô',
    ],
    treatment: [
      'Tưới phun mưa rửa lá khi điều kiện cho phép để giảm mật độ nhện và trứng trên tán',
      'Phun thuốc đặc trị nhện được phép dùng trên chè khi mật độ vượt ngưỡng gây hại, phun kỹ hai mặt lá',
      'Luân phiên nhóm hoạt chất để tránh hiện tượng nhện đỏ kháng thuốc',
    ],
    prevention: [
      'Tủ gốc bằng rơm rạ hoặc cỏ khô và tưới ẩm hợp lý trong mùa nắng hạn',
      'Hạn chế phun thuốc trừ sâu hóa học tràn lan nhằm giữ cân bằng thiên địch',
      'Kiểm tra mặt trên lá bằng kính lúp cầm tay ở các khu vực ven đường hoặc sườn đồi khô nắng',
    ],
  },
  {
    classId: 5,
    diseaseId: 'green-mirid-bug',
    diseaseName: 'Bọ xít xanh / Bọ cánh tơ hại chè',
    scientificName: 'Empoasca flavescens / Thrips spp.',
    isHealthy: false,
    severity: 'medium',
    description:
      'Nhóm sâu chích hút búp non gồm rầy xanh, bọ xít xanh và bọ cánh tơ. Chúng chích hút nhựa ở búp non, mặt dưới lá non và gân chính, làm mép lá xoăn lại, biến màu và cháy khô hình vòm cung.',
    symptoms: [
      'Lá non bị chích dọc gân chính, mặt dưới xuất hiện vệt nâu thẫm hoặc sần sùi dọc theo gân',
      'Mép lá non cong cụp hoặc xoăn lại, phiến lá dày cứng và vàng dần ở chóp lá',
      'Trường hợp nặng, mép và chóp lá cháy khô màu nâu đỏ hình vòm cung, búp chè ngắn và cứng',
    ],
    causes: [
      'Thời tiết ấm ẩm xen kẽ nắng ráo giúp rầy xanh và bọ cánh tơ phát triển mạnh theo lứa búp non',
      'Bón thừa phân đạm tạo nhiều búp non mềm thu hút côn trùng chích hút',
      'Không thu hái kịp thời hoặc bỏ sót búp còi trên tán sau lứa hái',
    ],
    treatment: [
      'Hái kỹ toàn bộ búp đến lứa và búp bị hại để cắt đứt nguồn thức ăn và trứng sâu non',
      'Phun thuốc đặc trị nhóm sâu chích hút có trong danh mục cho phép trên chè khi mật độ vượt ngưỡng',
      'Đảm bảo đúng thời gian cách ly và nguyên tắc 4 đúng khi phun xử lý',
    ],
    prevention: [
      'Bón phân cân đối NPK, tránh lạm dụng đạm làm chồi lá quá non mềm',
      'Thu hái chè đúng chu kỳ lứa búp để giảm nơi đẻ trứng của rầy xanh và bọ cánh tơ',
      'Tưới phun giữ ẩm và duy trì mật độ thiên địch tự nhiên trên nương chè',
    ],
  },
  {
    classId: 6,
    diseaseId: 'healthy-leaf',
    diseaseName: 'Lá chè khỏe mạnh',
    scientificName: 'Camellia sinensis',
    isHealthy: true,
    severity: 'low',
    description:
      'Mẫu lá chè xanh tốt tự nhiên, không ghi nhận vết bệnh nấm/tảo hay dấu vết chích hút điển hình của sâu hại trên bề mặt phiến lá. Cần tiếp tục theo dõi định kỳ tại vườn để phát hiện sớm biến động bất thường.',
    symptoms: [
      'Phiến lá xanh đều, bề mặt sạch, không có đốm thối nâu, chấm xám hay lớp phấn/nhung lạ',
      'Mép lá nguyên vẹn, không bị xoăn cụp hay cháy khô chóp lá',
      'Hệ gân lá rõ nét, không có vết chích thâm đen hay chấm trắng dọc gân chính',
    ],
    causes: [
      'Không phát hiện dấu hiệu bệnh lý hoặc sâu chích hút trên mẫu ảnh tải lên',
      'Vườn chè đang được chăm sóc và quản lý dinh dưỡng tương đối ổn định',
    ],
    treatment: [
      'Không cần phun thuốc xử lý bệnh hại',
      'Duy trì lịch chăm sóc, tưới ẩm và thu hái theo đúng quy trình kỹ thuật',
    ],
    prevention: [
      'Thăm nương chè định kỳ sau các đợt mưa dài hoặc nắng hạn kéo dài để phát hiện sớm sâu bệnh',
      'Bón phân cân đối hữu cơ – vô cơ và đốn tạo tán thông thoáng theo mùa',
      'Kiểm tra cả mặt dưới lá non và mặt trên lá bánh tẻ khi đánh giá tình trạng toàn vườn',
    ],
  },
];
