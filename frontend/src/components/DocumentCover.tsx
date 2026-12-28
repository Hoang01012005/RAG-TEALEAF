/** Đường luống chè, dùng làm bìa tài liệu. `seed` khác nhau thì dáng đồi khác nhau. */
function rows(seed: number): string[] {
  return Array.from({ length: 13 }, (_, i) => {
    const points = Array.from({ length: 21 }, (_, k) => {
      const x = k * 8;
      const hill = 34 * Math.exp(-(((x - 45 - seed * 55) / 42) ** 2)) + 12 * Math.sin(x / 26 + seed * 2);
      return `${x},${(92 + i * 11 - hill * (1 - i / 15)).toFixed(1)}`;
    });
    return `M${points.join(' L')}`;
  });
}

export default function DocumentCover({ seed, pages }: { seed: number; pages: number }) {
  return (
    <div className="relative aspect-[3/4] w-32 shrink-0 overflow-hidden rounded-lg bg-side shadow-[0_14px_28px_-10px_rgb(8_36_26/0.5)] sm:w-40">
      <svg viewBox="0 0 160 213" preserveAspectRatio="xMidYMax slice" className="absolute inset-0 h-full w-full" aria-hidden="true">
        <circle cx={118 - seed * 70} cy="46" r="15" className="fill-bud" />
        <g fill="none" strokeWidth="5" strokeLinecap="round" className="stroke-hill-bush">
          {rows(seed).map((d) => (
            <path key={d} d={d} />
          ))}
        </g>
      </svg>
      <span className="absolute bottom-2 left-2 rounded-md bg-side px-2 py-0.5 text-xs font-medium tabular-nums text-side-text">
        {pages} trang
      </span>
    </div>
  );
}
