const KEY = 'tea-leaf-ai:motion';

/** Người dùng đã chọn trong ứng dụng thì theo lựa chọn đó, chưa chọn thì theo cài đặt của máy. */
export function loadMotion(): boolean {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved) return saved === 'on';
  } catch {
    // localStorage bị chặn: dùng cài đặt của máy
  }
  return !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export function saveMotion(on: boolean): void {
  try {
    localStorage.setItem(KEY, on ? 'on' : 'off');
  } catch {
    // Không lưu được thì lựa chọn chỉ có tác dụng tới khi tải lại trang
  }
}

/** Lớp `still` ở thẻ html tắt mọi hiệu ứng, xem index.css. */
export const applyMotion = (on: boolean) => document.documentElement.classList.toggle('still', !on);

export const isStill = () => document.documentElement.classList.contains('still');
