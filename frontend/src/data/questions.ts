import { Bug, Calculator, CalendarDays, CloudRain, Hourglass, Leaf, Scale, ShieldCheck, Sprout, type LucideIcon } from 'lucide-react';

/** Câu gửi thay người dùng khi chỉ đính kèm ảnh mà không gõ gì. */
export const DEFAULT_IMAGE_QUESTION = 'Hãy phân tích ảnh lá chè này giúp tôi.';

export const DISCLAIMER = 'Thông tin để tham khảo kỹ thuật, không thay thế giám định tại vườn.';

interface QuestionGroup {
  title: string;
  questions: { text: string; icon: LucideIcon }[];
}

export function suggestedQuestions(today = new Date()): QuestionGroup[] {
  return [
    {
      title: 'Sâu bệnh',
      questions: [
        { text: 'Các bệnh và sâu hại thường gặp trên cây chè là gì?', icon: Bug },
        { text: 'Phân biệt bệnh chấm xám với bệnh đốm nâu', icon: Scale },
        { text: 'Búp chè cong queo, thui đen là bị gì?', icon: Sprout },
      ],
    },
    {
      title: 'Chăm sóc',
      questions: [
        { text: `Tháng ${today.getMonth() + 1} nên làm gì cho chè?`, icon: CalendarDays },
        { text: 'Bón bao nhiêu urê cho 5 sào chè 2 tuổi?', icon: Calculator },
        { text: 'Hái chè mấy lá một tôm?', icon: Leaf },
      ],
    },
    {
      title: 'Dùng thuốc',
      questions: [
        { text: 'Nguyên tắc 4 đúng khi phun thuốc là gì?', icon: ShieldCheck },
        { text: 'Phun thuốc xong bao lâu thì được hái?', icon: Hourglass },
        { text: 'Trời mưa có phun thuốc được không?', icon: CloudRain },
      ],
    },
  ];
}
