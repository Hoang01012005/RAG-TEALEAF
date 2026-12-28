/**
 * Nương chè 3D. Trục x sang phải, y lên trên, z ra xa; đơn vị gần bằng mét.
 * Địa hình là một lưới duy nhất nên mỗi điểm ảnh chỉ tô khoảng một lần, chạy được trên card đồ hoạ tích hợp.
 */
const COMMON = /* glsl */ `#version 300 es
precision highp float;

uniform float uTime;
uniform vec3 uCamera;
uniform vec2 uTilt;      // xoay ngang, ngẩng
uniform vec2 uLens;      // nửa góc nhìn theo x, y (tan)

float hash(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1, 0)), f.x),
    mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x),
    f.y
  );
}

float mound(vec2 p, vec2 center, vec2 size) {
  vec2 d = (p - center) / size;
  return exp(-dot(d, d));
}

/** Dáng đồi, chưa có luống chè. */
float hills(vec2 p) {
  float h = 15.0 * mound(p, vec2(30.0, 62.0), vec2(24.0, 26.0));
  h += 9.0 * mound(p, vec2(-34.0, 78.0), vec2(26.0, 24.0));
  h += 5.5 * mound(p, vec2(-13.0, 30.0), vec2(13.0, 11.0));
  h += 4.0 * mound(p, vec2(14.0, 22.0), vec2(9.0, 10.0));
  h += 17.0 * smoothstep(85.0, 170.0, p.y) * noise(p * 0.022 + 4.0);
  h += 1.8 * noise(p * 0.075) * smoothstep(4.0, 26.0, p.y);
  return h;
}

/** Toạ độ ngang luống: mỗi đơn vị là một luống, uốn theo sườn đồi. */
float rowCoord(vec2 p, float h) {
  return (p.y * 0.62 + p.x * 0.2 + h * 1.15 + 2.6 * noise(p * 0.05 + 9.0)) / 1.45;
}

/** Mặt cắt một luống chè: tán tròn, rãnh hẹp. */
float hedge(float r) {
  float d = abs(fract(r) - 0.5) * 2.0;
  return 1.0 - smoothstep(0.58, 0.97, d) * 0.84 - d * d * 0.16;
}

vec3 rotateView(vec3 v) {
  float cy = cos(uTilt.x), sy = sin(uTilt.x);
  float cp = cos(uTilt.y), sp = sin(uTilt.y);
  v = vec3(v.x, v.y * cp + v.z * sp, -v.y * sp + v.z * cp);
  return vec3(v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy);
}

vec3 toView(vec3 v) {
  float cy = cos(uTilt.x), sy = sin(uTilt.x);
  float cp = cos(uTilt.y), sp = sin(uTilt.y);
  v = vec3(v.x * cy - v.z * sy, v.y, v.x * sy + v.z * cy);
  return vec3(v.x, v.y * cp - v.z * sp, v.y * sp + v.z * cp);
}
`;

const SKY = /* glsl */ `
uniform vec3 uSkyTop;
uniform vec3 uSkyLow;
uniform vec3 uSun;
uniform vec3 uSunDir;
uniform float uNight;

vec3 skyColor(vec3 dir) {
  float up = clamp(dir.y * 2.1, 0.0, 1.0);
  vec3 c = mix(uSkyLow, uSkyTop, pow(up, 0.7));
  float s = max(dot(dir, uSunDir), 0.0);
  float glow = pow(s, 7.0) * 0.42 + pow(s, 60.0) * 0.4;
  return mix(c, uSun, glow * mix(1.0, 0.35, uNight));
}
`;

export const SKY_VERTEX = /* glsl */ `${COMMON}
out vec3 vDir;
out vec2 vScreen;
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  vDir = rotateView(vec3(p * uLens, 1.0));
  vScreen = p * uLens;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

export const SKY_FRAGMENT = /* glsl */ `${COMMON}${SKY}
in vec3 vDir;
in vec2 vScreen;
out vec4 color;

float ridge(float x, float seed, float scale) {
  return noise(vec2(x * scale, seed)) * 0.65 + noise(vec2(x * scale * 2.7, seed + 7.0)) * 0.26
    + noise(vec2(x * scale * 8.0, seed + 3.0)) * 0.07;
}

void main() {
  vec3 dir = normalize(vDir);
  vec3 c = skyColor(dir);
  // Đo trên mặt phẳng ảnh để mặt trời, mặt trăng tròn đều dù ở rìa khung hình
  vec3 sunView = toView(uSunDir);
  float disc = smoothstep(0.0375, 0.036, length(vScreen - sunView.xy / sunView.z));
  c = mix(c, mix(vec3(1.0), uSun, 0.25), disc);

  // Mây mỏng
  vec2 q = dir.xz / max(dir.y + 0.12, 0.05);
  float cloud = noise(q * vec2(0.9, 2.2) + uTime * 0.012) * 0.6 + noise(q * vec2(2.4, 5.0) - uTime * 0.02) * 0.4;
  c = mix(c, mix(vec3(1.0), uSun, 0.3), smoothstep(0.52, 0.95, cloud) * 0.45 * (1.0 - uNight * 0.93) * smoothstep(0.02, 0.2, dir.y));

  if (uNight > 0.01) {
    vec2 g = vec2(atan(dir.x, dir.z), dir.y) * 90.0;
    vec2 cell = floor(g);
    vec2 at = vec2(hash(cell), hash(cell + 17.0)) * 0.7 + 0.15;
    float bright = step(0.86, hash(cell + 41.0));
    float twinkle = 0.65 + 0.35 * sin(uTime * 1.3 + hash(cell) * 40.0);
    c += bright * twinkle * uNight * smoothstep(0.11, 0.0, length(fract(g) - at)) * smoothstep(0.08, 0.3, dir.y);
  }

  // Ba lớp núi xa, lớp sau nhạt hơn vì hơi nước
  float angle = atan(dir.x, dir.z);
  for (int i = 0; i < 3; i++) {
    float k = float(i);
    float top = 0.205 - k * 0.045 + (ridge(angle + 5.0, 3.0 + k * 5.0, 2.6 + k * 1.3) - 0.5) * (0.17 - k * 0.02);
    float body = smoothstep(top + 0.0016, top - 0.0016, dir.y);
    vec3 tint = mix(uSkyLow, uSkyTop * 0.62, 0.26 + k * 0.17);
    tint = mix(tint, uSkyLow, smoothstep(top, top - 0.13, dir.y) * 0.75);
    c = mix(c, tint, body);
  }
  color = vec4(c, 1.0);
}
`;

export const LAND_VERTEX = /* glsl */ `${COMMON}
in vec2 aGrid;           // x: -1..1, y: 0..1
out vec3 vWorld;

const float NEAR = 1.6;
const float FAR = 210.0;

void main() {
  // Lưới dày ở gần, thưa dần ra xa
  float z = NEAR * pow(FAR / NEAR, aGrid.y);
  vec2 p = vec2(aGrid.x * z * uLens.x * 1.35 + uCamera.x, z);
  float h = hills(p);
  float lift = 1.0 - smoothstep(16.0, 34.0, z);
  h += hedge(rowCoord(p, h)) * 0.95 * lift + (noise(p * 2.3) - 0.5) * 0.28 * lift;
  vWorld = vec3(p.x, h, p.y);

  vec3 v = toView(vWorld - uCamera);
  gl_Position = vec4(v.xy / uLens, (v.z * (FAR + 1.0) - 2.0 * FAR) / (FAR - 1.0), v.z);
}
`;

export const LAND_FRAGMENT = /* glsl */ `${COMMON}${SKY}
uniform vec3 uLeaf;
uniform vec3 uShade;
uniform float uMist;
in vec3 vWorld;
out vec4 color;

float surface(vec2 p, float detail) {
  float h = hills(p);
  return h + (hedge(rowCoord(p, h)) * 0.95 + (noise(p * 2.3) - 0.5) * 0.28) * detail;
}

void main() {
  vec2 p = vWorld.xz;
  vec3 toEye = uCamera - vWorld;
  float dist = length(toEye);
  float r = rowCoord(p, hills(p));
  // Luống nhỏ hơn vài điểm ảnh thì hoà vào màu đồi, tránh nhiễu
  float detail = 1.0 - smoothstep(0.22, 0.6, fwidth(r));

  float e = max(0.03, dist * 0.0018);
  float h0 = surface(p, detail);
  vec3 n = normalize(vec3(h0 - surface(p + vec2(e, 0), detail), e, h0 - surface(p + vec2(0, e), detail)));

  // Lá búp: sần gần ống kính, có gió lướt qua
  float close = 1.0 - smoothstep(6.0, 34.0, dist);
  // Cộng độ cao vào toạ độ để lá không bị kéo vệt ở sườn luống dốc
  vec2 q = p + vec2(vWorld.y * 0.7, vWorld.y * 1.1);
  float leaves = noise(q * 11.0) * 0.55 + noise(q * 25.0) * 0.45;
  float wind = noise(p * 0.16 - vec2(uTime * 0.28, uTime * 0.1));
  n = normalize(n + vec3(leaves - 0.5, 0.0, noise(q * 11.0 + 31.0) - 0.5) * 0.9 * close);

  float crown = mix(0.62, hedge(r), detail);
  float light = clamp(dot(n, uSunDir) * 0.62 + 0.38, 0.0, 1.0);
  vec3 leaf = mix(uShade, uLeaf, smoothstep(0.1, 0.95, crown) * (0.35 + 0.65 * light));
  leaf *= mix(1.0, 0.66 + leaves * 0.66, close);
  // Búp non sáng màu trên mặt tán
  leaf = mix(leaf, uLeaf * 1.22, smoothstep(0.62, 0.86, leaves) * smoothstep(0.7, 0.98, crown) * close * 0.6 * (0.4 + light));
  leaf *= 0.9 + 0.2 * noise(p * 0.11 + 2.0);
  // Ánh nắng xuyên mép tán và vệt gió
  float rim = pow(1.0 - max(dot(n, normalize(toEye)), 0.0), 3.0);
  leaf += uSun * (rim * 0.13 + smoothstep(0.55, 0.9, wind) * 0.07 * crown) * light * (1.0 - uNight * 0.55);
  leaf *= mix(0.5, 1.0, smoothstep(0.0, 0.45, crown));

  // Xa thì mờ dần vào trời, thung lũng đọng sương
  vec3 air = skyColor(normalize(vec3(-toEye.x, max(-toEye.y, 0.0) + dist * 0.04, -toEye.z)));
  float haze = 1.0 - exp(-pow(dist * 0.0105, 1.6));
  float drift = noise(p * 0.035 + vec2(uTime * 0.03, 0.0)) * 0.65 + noise(p * 0.09 - vec2(uTime * 0.045, 0.0)) * 0.35;
  float pool = smoothstep(7.5, 0.5, vWorld.y) * smoothstep(20.0, 52.0, dist) * smoothstep(0.24, 0.72, drift);
  color = vec4(mix(leaf, air, clamp(haze + pool * 0.8 * uMist, 0.0, 1.0)), 1.0);
}
`;
