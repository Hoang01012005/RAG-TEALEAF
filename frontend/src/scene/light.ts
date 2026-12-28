type Rgb = [number, number, number];

/** Ánh sáng của cảnh. Màu viết theo thang 0 đến 1. */
export interface Light {
  skyTop: Rgb;
  skyLow: Rgb;
  sun: Rgb;
  /** Hướng về phía mặt trời hoặc mặt trăng. */
  sunDir: Rgb;
  leaf: Rgb;
  shade: Rgb;
  mist: number;
  night: number;
}

const rgb = (hex: string): Rgb => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255) as Rgb;

const DAWN: Light = {
  skyTop: rgb('#a9d3d6'),
  skyLow: rgb('#fbe3cd'),
  sun: rgb('#ffc98a'),
  sunDir: [0.42, 0.2, 0.88],
  leaf: rgb('#8fc04a'),
  shade: rgb('#12402f'),
  mist: 1,
  night: 0,
};

const DAY: Light = {
  skyTop: rgb('#a9cfd0'),
  skyLow: rgb('#f5edd6'),
  sun: rgb('#ffeab5'),
  sunDir: [0.5, 0.62, 0.6],
  leaf: rgb('#92bb45'),
  shade: rgb('#0f4632'),
  mist: 0.6,
  night: 0,
};

const DUSK: Light = {
  skyTop: rgb('#a5bfd6'),
  skyLow: rgb('#ffd3a6'),
  sun: rgb('#ff9d5c'),
  sunDir: [0.36, 0.13, 0.92],
  leaf: rgb('#9bb03f'),
  shade: rgb('#1b3a30'),
  mist: 0.75,
  night: 0,
};

const NIGHT: Light = {
  skyTop: rgb('#071a24'),
  skyLow: rgb('#24505a'),
  sun: rgb('#dcecf0'),
  sunDir: [0.6, 0.3, 0.87],
  leaf: rgb('#3f7f62'),
  shade: rgb('#04140f'),
  mist: 0.9,
  night: 1,
};

/** Giao diện tối là đêm trăng; giao diện sáng thì theo giờ thật nơi người xem. */
export function lightFor(dark: boolean, hour: number): Light {
  if (dark) return NIGHT;
  if (hour < 9) return DAWN;
  return hour < 16 ? DAY : DUSK;
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const mixRgb = (a: Rgb, b: Rgb, t: number) => a.map((v, i) => mix(v, b[i], t)) as Rgb;

export function blend(a: Light, b: Light, t: number): Light {
  return {
    skyTop: mixRgb(a.skyTop, b.skyTop, t),
    skyLow: mixRgb(a.skyLow, b.skyLow, t),
    sun: mixRgb(a.sun, b.sun, t),
    sunDir: mixRgb(a.sunDir, b.sunDir, t),
    leaf: mixRgb(a.leaf, b.leaf, t),
    shade: mixRgb(a.shade, b.shade, t),
    mist: mix(a.mist, b.mist, t),
    night: mix(a.night, b.night, t),
  };
}

export function unit([x, y, z]: Rgb): Rgb {
  const length = Math.hypot(x, y, z);
  return [x / length, y / length, z / length];
}
