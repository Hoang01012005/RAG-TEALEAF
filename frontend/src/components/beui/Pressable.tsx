import { motion, type HTMLMotionProps, type Transition } from 'motion/react';
import { SPRING_PRESS } from './ease';
import { useLiveTransition } from './useLiveTransition';

interface Props extends Omit<HTMLMotionProps<'button'>, 'transition'> {
  transition?: Transition;
}

/** Nút lún xuống khi nhấn (beUI: Button). */
export default function Pressable({ transition = SPRING_PRESS, ...rest }: Props) {
  return <motion.button type="button" whileTap={{ scale: 0.97 }} transition={useLiveTransition(transition)} {...rest} />;
}
