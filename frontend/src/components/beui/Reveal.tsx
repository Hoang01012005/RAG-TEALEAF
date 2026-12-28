import type { ReactNode } from 'react';
import { motion } from 'motion/react';
import { EASE_OUT } from './ease';

interface Props {
  children: ReactNode;
  /** Thứ tự trong nhóm, mục sau hiện trễ hơn mục trước một chút. */
  index?: number;
  as?: 'div' | 'li';
  className?: string;
}

const STEP = 0.05;
const MAX_STEPS = 8;

/** Nội dung nổi lên khi cuộn tới (beUI: ScrollReveal). */
export default function Reveal({ children, index = 0, as = 'div', className }: Props) {
  const Tag = as === 'li' ? motion.li : motion.div;
  return (
    <Tag
      initial={{ opacity: 0, y: 14, filter: 'blur(6px)' }}
      whileInView={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
      viewport={{ once: true, amount: 0.1 }}
      transition={{ duration: 0.5, ease: EASE_OUT, delay: Math.min(index, MAX_STEPS) * STEP }}
      className={className}
    >
      {children}
    </Tag>
  );
}
