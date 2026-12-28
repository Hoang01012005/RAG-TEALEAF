/**
 * Nhịp chuyển động của beUI (https://beui.dev, giấy phép MIT, xem LICENSE cùng thư mục).
 * Các component ở đây viết lại cho React 18, Tailwind 3 và bảng màu của ứng dụng.
 */
export const EASE_OUT = [0.16, 1, 0.3, 1] as const;

/** Phản hồi khi nhấn nút. */
export const SPRING_PRESS = { type: 'spring', stiffness: 500, damping: 30, mass: 0.6 } as const;
/** Đổi biểu tượng hoặc chữ ngay trong một nút. */
export const SPRING_SWAP = { type: 'spring', stiffness: 460, damping: 30, mass: 0.55 } as const;
/** Hộp thoại và thanh bên mở ra. */
export const SPRING_PANEL = { type: 'spring', stiffness: 420, damping: 40, mass: 0.5 } as const;
/** Nền đánh dấu trượt giữa các lựa chọn. */
export const SPRING_LAYOUT = { type: 'spring', stiffness: 360, damping: 32, mass: 0.6 } as const;
