import type { ReactNode } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { EASE_OUT } from './ease';

/**
 * Mở và đóng một khối nội dung (beUI: AgentDisclosure). Khối chiếm đủ chiều cao ngay khi mở, chỉ phần nhìn thấy được
 * kéo dần xuống, nên cuộn tới một dòng bên trong vẫn đúng chỗ.
 */
export default function Disclosure({ open, children }: { open: boolean; children: ReactNode }) {
  return (
    <AnimatePresence initial={false}>
      {open && (
        <motion.div
          initial={{ opacity: 0, y: -4, clipPath: 'inset(0 0 100% 0)' }}
          animate={{ opacity: 1, y: 0, clipPath: 'inset(0 0 0% 0)', transition: { duration: 0.28, ease: EASE_OUT } }}
          exit={{ opacity: 0, y: -4, clipPath: 'inset(0 0 100% 0)', transition: { duration: 0.14, ease: EASE_OUT } }}
        >
          {children}
        </motion.div>
      )}
    </AnimatePresence>
  );
}
