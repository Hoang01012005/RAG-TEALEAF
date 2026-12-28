import { useReducedMotionConfig, type Transition } from 'motion/react';

/**
 * Thư viện chỉ đọc nút bật tắt chuyển động lúc phần tử vừa hiện ra. Phần tử ở lại màn hình lâu (nút bấm, công tắc)
 * dùng hook này để theo đúng lựa chọn hiện tại.
 */
export function useLiveTransition(transition: Transition): Transition {
  const still = useReducedMotionConfig() ?? false;
  // Dùng Object.assign vì kiểu Transition chưa khai báo `reduceMotion`, dù thư viện có hỗ trợ
  return Object.assign({}, transition, { reduceMotion: still });
}
