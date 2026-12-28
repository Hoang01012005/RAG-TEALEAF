/** `growing`: nét vẽ mọc dần rồi thu lại, dùng khi đang chờ. */
export function TeaBudMark({ className = 'h-5 w-5', growing = false }: { className?: string; growing?: boolean }) {
  const stroke = growing ? { pathLength: 1, strokeDasharray: 1, className: 'animate-sprout' } : {};
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      <path d="M12 20.5V9.5" {...stroke} />
      <path d="M12 14C12 9.8 8.6 6.5 4.5 6.5c0 4.1 3.4 7.5 7.5 7.5Z" {...stroke} />
      <path d="M12 11.2c0-4 3.2-7.2 7.2-7.2 0 4-3.2 7.2-7.2 7.2Z" {...stroke} />
    </svg>
  );
}

export default function AppLogo({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex min-w-0 items-center gap-2.5">
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-bud text-ink">
        <TeaBudMark />
      </div>
      {!compact && <span className="truncate font-display text-xl font-medium">Tea Leaf AI</span>}
    </div>
  );
}
