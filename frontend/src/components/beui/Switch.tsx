import { useState } from 'react';
import { motion } from 'motion/react';
import { useLiveTransition } from './useLiveTransition';

/** Núm nặng tay: đi chắc, không rung (beUI: Switch). */
const THUMB_SPRING = { type: 'spring', stiffness: 800, damping: 80, mass: 4 } as const;
const TRAVEL = 20;
const STRETCH = 4;

interface Props {
  checked: boolean;
  onChange: () => void;
  labelledBy: string;
  describedBy?: string;
}

export default function Switch({ checked, onChange, labelledBy, describedBy }: Props) {
  const transition = useLiveTransition(THUMB_SPRING);
  const [pressed, setPressed] = useState(false);
  const release = () => setPressed(false);
  // Đang nhấn thì núm giãn về phía sắp trượt tới
  const stretch = pressed ? STRETCH : 0;
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-labelledby={labelledBy}
      aria-describedby={describedBy}
      onClick={onChange}
      onPointerDown={() => setPressed(true)}
      onPointerUp={release}
      onPointerLeave={release}
      onPointerCancel={release}
      className={`mt-0.5 inline-flex h-6 w-11 shrink-0 items-center rounded-full px-0.5 transition-colors duration-200 ${
        checked ? 'bg-primary' : 'bg-border'
      }`}
    >
      <motion.span
        initial={false}
        animate={{ x: checked ? TRAVEL - stretch : 0, width: 20 + stretch }}
        transition={transition}
        className="block h-5 rounded-full bg-cream shadow"
      />
    </button>
  );
}
