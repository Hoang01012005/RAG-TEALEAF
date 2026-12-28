import type { ReactNode } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { SPRING_SWAP } from './ease';

interface Props {
  /** Đổi giá trị này thì nội dung cũ mờ đi và nội dung mới hiện ra. */
  id: string;
  children: ReactNode;
  className?: string;
}

/** Đổi biểu tượng hoặc nhãn tại chỗ (beUI: IconSwap). Phần tử cha phải có `relative`. */
export default function Swap({ id, children, className = '' }: Props) {
  return (
    <AnimatePresence mode="popLayout" initial={false}>
      <motion.span
        key={id}
        initial={{ opacity: 0, scale: 0.6, filter: 'blur(2px)' }}
        animate={{ opacity: 1, scale: 1, filter: 'blur(0px)' }}
        exit={{ opacity: 0, scale: 0.6, filter: 'blur(2px)' }}
        transition={SPRING_SWAP}
        className={`inline-grid place-items-center ${className}`}
      >
        {children}
      </motion.span>
    </AnimatePresence>
  );
}
