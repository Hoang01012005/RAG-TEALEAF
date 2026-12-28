import { useEffect, useRef, useState } from 'react';
import { animate, useReducedMotionConfig } from 'motion/react';
import { EASE_OUT } from './ease';

/** Số đếm dần tới giá trị mới (beUI: AnimatedNumber). Trình đọc màn hình chỉ đọc số cuối cùng. */
export default function AnimatedNumber({ value, suffix = '' }: { value: number; suffix?: string }) {
  const still = useReducedMotionConfig();
  const [shown, setShown] = useState(still ? value : 0);
  const shownRef = useRef(shown);

  useEffect(() => {
    const show = (n: number) => {
      shownRef.current = n;
      setShown(n);
    };
    if (still) {
      show(value);
      return;
    }
    const count = animate(shownRef.current, value, { duration: 0.9, ease: EASE_OUT, onUpdate: show });
    return () => count.stop();
  }, [value, still]);

  return (
    <>
      <span className="sr-only">
        {value}
        {suffix}
      </span>
      <span aria-hidden="true">
        {Math.round(shown)}
        {suffix}
      </span>
    </>
  );
}
