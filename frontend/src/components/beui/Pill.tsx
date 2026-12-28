import { motion } from 'motion/react';
import { SPRING_LAYOUT } from './ease';

/**
 * Nền đánh dấu lựa chọn, trượt từ mục cũ sang mục mới (beUI: Tabs).
 * Các mục dùng chung một `group`; mục chứa nó phải có `relative isolate`.
 */
export default function Pill({ group, className }: { group: string; className: string }) {
  return (
    <motion.span layoutId={group} aria-hidden="true" transition={SPRING_LAYOUT} className={`absolute inset-0 -z-10 ${className}`} />
  );
}
