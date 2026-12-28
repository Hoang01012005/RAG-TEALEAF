import type { ReactNode } from 'react';
import type { LucideIcon } from 'lucide-react';
import { motion, type HTMLMotionProps } from 'motion/react';
import AnimatedNumber from '@/components/beui/AnimatedNumber';
import { EASE_OUT } from '@/components/beui/ease';
import Pressable from '@/components/beui/Pressable';
import Swap from '@/components/beui/Swap';

export type Tone = 'neutral' | 'good' | 'warning' | 'danger';

const TONES: Record<Tone, string> = {
  neutral: 'bg-hover text-muted border-border',
  good: 'bg-primary-soft text-primary border-primary/25',
  warning: 'bg-warning-soft text-warning border-warning-border',
  danger: 'bg-danger-soft text-danger border-danger-border',
};

const BUTTONS = {
  primary: 'bg-primary text-on-primary hover:bg-primary-hover',
  outline: 'border border-border bg-card text-text hover:border-primary/60 hover:bg-hover',
};

interface ButtonProps extends Omit<HTMLMotionProps<'button'>, 'children'> {
  variant?: keyof typeof BUTTONS;
  icon?: LucideIcon;
  children: ReactNode;
}

export function Button({ variant = 'primary', icon: Icon, className = '', children, ...rest }: ButtonProps) {
  return (
    <Pressable
      className={`relative inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2.5 text-sm font-medium transition-colors disabled:opacity-50 ${BUTTONS[variant]} ${className}`}
      {...rest}
    >
      {Icon && <Icon className="h-4 w-4 shrink-0" />}
      {children}
    </Pressable>
  );
}

interface IconButtonProps extends Omit<HTMLMotionProps<'button'>, 'children'> {
  icon: LucideIcon;
  /** Đọc cho trình đọc màn hình và hiện khi rê chuột. */
  label: string;
  /** Vị trí của chú thích tự vẽ. Không đặt thì dùng chú thích mặc định của trình duyệt. */
  tooltip?: keyof typeof TOOLTIPS;
}

const TOOLTIPS = {
  topLeft: 'bottom-full left-0 mb-2',
  topRight: 'bottom-full right-0 mb-2',
  right: 'left-full top-1/2 ml-3 -translate-y-1/2',
};

export function IconButton({ icon: Icon, label, tooltip, className = '', ...rest }: IconButtonProps) {
  return (
    <Pressable
      whileTap={{ scale: 0.88 }}
      aria-label={label}
      title={tooltip ? undefined : label}
      className={`group/tip relative inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg transition-colors disabled:opacity-40 ${
        className || 'text-muted hover:bg-hover hover:text-text'
      }`}
      {...rest}
    >
      <Swap id={Icon.displayName ?? label}>
        <Icon className="h-4 w-4" />
      </Swap>
      {tooltip && (
        <span
          aria-hidden="true"
          className={`pointer-events-none absolute z-20 whitespace-nowrap rounded-lg bg-cream px-2.5 py-1.5 text-xs font-medium text-ink opacity-0 shadow-lg transition-opacity duration-150 group-hover/tip:opacity-100 group-focus-visible/tip:opacity-100 ${TOOLTIPS[tooltip]}`}
        >
          {label}
        </span>
      )}
    </Pressable>
  );
}

export function Badge({ tone = 'neutral', icon: Icon, children }: { tone?: Tone; icon?: LucideIcon; children: ReactNode }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${TONES[tone]}`}>
      {Icon && <Icon className="h-3.5 w-3.5 shrink-0" />}
      {children}
    </span>
  );
}

interface NoticeProps {
  tone?: Exclude<Tone, 'neutral' | 'good'>;
  icon: LucideIcon;
  /** Nút đặt bên phải, ví dụ "Thử lại". */
  action?: ReactNode;
  children: ReactNode;
}

export function Notice({ tone = 'warning', icon: Icon, action, children }: NoticeProps) {
  const isError = tone === 'danger';
  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: EASE_OUT }}
      role={isError ? 'alert' : undefined}
      className={`flex items-start gap-2.5 rounded-lg border px-3.5 py-2.5 text-[13px] leading-relaxed ${TONES[tone]}`}
    >
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div className={`min-w-0 flex-1 space-y-1 ${isError ? '' : 'text-text'}`}>{children}</div>
      {action}
    </motion.div>
  );
}

export function PageHeader({ title, children }: { title: string; children: ReactNode }) {
  return (
    <header className="space-y-3">
      <h1 className="text-4xl sm:text-5xl">{title}</h1>
      <p className="max-w-[68ch] text-base leading-relaxed text-muted">{children}</p>
    </header>
  );
}

export function ConfidenceBar({ value, label }: { value: number; label: string }) {
  const percent = Math.round(value * 100);
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between gap-3 text-xs">
        <span className="min-w-0 truncate text-muted">{label}</span>
        <span className="font-semibold tabular-nums text-text">
          <AnimatedNumber value={percent} suffix="%" />
        </span>
      </div>
      <div className="h-2 overflow-hidden rounded-full bg-hover">
        <div className="h-full origin-left animate-fill rounded-full bg-primary" style={{ width: `${percent}%` }} />
      </div>
    </div>
  );
}
