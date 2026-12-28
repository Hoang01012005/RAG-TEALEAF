/** Các hàng chè chạy theo đường đồng mức: càng gần người nhìn, bụi càng to và thưa. */
const ROWS = Array.from({ length: 7 }, (_, i) => {
  const y = 128 + i * 11 + i * i * 1.9;
  const size = 5 + i * 1.7;
  return {
    path: `M-20 ${y + 26} C 160 ${y - 22}, 330 ${y - 14}, 480 ${y + 12} S 720 ${y + 34}, 840 ${y - 4}`,
    size,
    gap: size * 1.28,
  };
});

/** Nương chè bậc thang ở màn hình chào. Màu đổi theo giao diện sáng, tối. */
export default function TeaHills({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 800 240" preserveAspectRatio="xMidYMax slice" className={className} aria-hidden="true">
      <path className="fill-hill-far" d="M0 104 C 90 62, 170 58, 262 92 S 430 40, 540 66 S 720 96, 800 58 V240 H0Z" />
      <path className="fill-hill-mid" d="M0 128 C 130 96, 210 104, 330 124 S 560 84, 660 98 S 760 120, 800 108 V240 H0Z" />
      <path className="fill-hill-near" d="M0 142 C 160 96, 330 104, 480 128 S 720 152, 800 112 V240 H0Z" />
      {ROWS.map((row) => (
        <path
          key={row.path}
          d={row.path}
          fill="none"
          strokeLinecap="round"
          strokeWidth={row.size}
          strokeDasharray={`0.1 ${row.gap}`}
          className="stroke-hill-bush"
        />
      ))}
    </svg>
  );
}
