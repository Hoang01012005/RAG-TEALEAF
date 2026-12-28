const LENGTH = 420;
const HALF_WIDTH = 92;
const TEETH = 22;
const VEINS = [0.16, 0.27, 0.38, 0.49, 0.6, 0.71, 0.81];

/** Nửa bề rộng phiến lá tại vị trí t dọc gân chính (0 là cuống, 1 là chóp). */
const halfWidth = (t: number) => HALF_WIDTH * Math.sin(Math.PI * t ** 0.86) ** 0.82;

/** Một mép lá có răng cưa, đặc trưng của lá chè. */
function edge(side: 1 | -1): string {
  const points: string[] = [];
  for (let i = 1; i < TEETH; i++) {
    const t = i / TEETH;
    const width = halfWidth(t);
    points.push(`L${((t - 0.012) * LENGTH).toFixed(1)} ${(side * (width + 3)).toFixed(1)}`);
    points.push(`L${((t + 0.004) * LENGTH).toFixed(1)} ${(side * (width - 1.5)).toFixed(1)}`);
  }
  return points.join(' ');
}

const half = (side: 1 | -1) => `M0 0 ${edge(side)} L${LENGTH} 0 Z`;

function vein(t: number, side: 1 | -1): string {
  const x = t * LENGTH;
  const tip = Math.min(t + 0.15, 0.97);
  const y = side * halfWidth(tip) * 0.86;
  return `M${x} 0 Q${x + 26} ${y * 0.62} ${tip * LENGTH} ${y}`;
}

/** Lá chè vẽ sẵn, gợi ý cách đặt lá trong khung ảnh. */
export default function LeafOutline({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="-60 -110 500 220" className={className} aria-hidden="true">
      <path d={half(-1)} className="fill-hill-bush" />
      <path d={half(1)} className="fill-hill-near" />
      <g fill="none" strokeLinecap="round" className="stroke-bud">
        <path d={`M-50 10 Q-20 3 0 0 H${LENGTH - 4}`} strokeWidth="4" />
        <g strokeWidth="1.8" opacity="0.75">
          {VEINS.map((t) => (
            <path key={t} d={`${vein(t, 1)} ${vein(t, -1)}`} />
          ))}
        </g>
      </g>
    </svg>
  );
}
