import { flushSync } from 'react-dom';
import { isStill } from './motion';

interface ViewTransition {
  ready: Promise<void>;
  finished: Promise<void>;
}

type MorphingDocument = Document & { startViewTransition?: (update: () => void) => ViewTransition };

/**
 * Đổi màn hình với hiệu ứng chuyển cảnh: phần tử có cùng `view-transition-name` sẽ trượt từ chỗ cũ sang chỗ mới.
 * Trình duyệt không hỗ trợ, hoặc người dùng tắt chuyển động, thì đổi ngay.
 */
export function morph(update: () => void): void {
  const doc = document as MorphingDocument;
  if (!doc.startViewTransition || isStill()) {
    update();
    return;
  }
  const transition = doc.startViewTransition(() => flushSync(update));
  // Bị lần chuyển sau chen ngang thì trình duyệt bỏ hiệu ứng, màn hình vẫn đổi đúng
  transition.ready.catch(() => undefined);
}

/**
 * Đổi giao diện sáng tối: màu mới loang ra thành vòng tròn từ nút vừa bấm (beUI: ThemeToggle).
 * Phần tạo hình nằm ở `data-theme-reveal` trong index.css.
 */
export function revealTheme(update: () => void, button: HTMLElement): void {
  const doc = document as MorphingDocument;
  if (!doc.startViewTransition || isStill()) {
    update();
    return;
  }
  const root = document.documentElement;
  const { left, top, width, height } = button.getBoundingClientRect();
  root.style.setProperty('--reveal-origin', `${left + width / 2}px ${top + height / 2}px`);
  root.dataset.themeReveal = '';
  const transition = doc.startViewTransition(() => flushSync(update));
  transition.ready.catch(() => undefined);
  void transition.finished.finally(() => delete root.dataset.themeReveal);
}
