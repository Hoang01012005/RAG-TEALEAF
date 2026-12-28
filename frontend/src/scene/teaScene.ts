import { blend, unit, type Light } from './light';
import { LAND_FRAGMENT, LAND_VERTEX, SKY_FRAGMENT, SKY_VERTEX } from './shaders';

const COLUMNS = 300;
const ROWS = 380;
const FRAME_MS = 1000 / 30;
const MAX_PIXEL_RATIO = 1.5;
/** Máy vẽ chậm hơn mức này thì hạ độ nét thay vì để giật. */
const SLOW_FRAME_MS = 50;
const INTRO_SECONDS = 2.4;
const RELIGHT_SECONDS = 1.2;

function compile(gl: WebGL2RenderingContext, vertex: string, fragment: string): WebGLProgram {
  const program = gl.createProgram();
  if (!program) throw new Error('Không tạo được chương trình WebGL');
  for (const [type, source] of [
    [gl.VERTEX_SHADER, vertex],
    [gl.FRAGMENT_SHADER, fragment],
  ] as const) {
    const shader = gl.createShader(type);
    if (!shader) throw new Error('Không tạo được shader');
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.bindAttribLocation(program, 0, 'aGrid');
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const logs = (gl.getAttachedShaders(program) ?? []).map((s) => gl.getShaderInfoLog(s)).join('\n');
    throw new Error(logs || gl.getProgramInfoLog(program) || 'Shader lỗi');
  }
  return program;
}

function gridMesh() {
  const points = new Float32Array((COLUMNS + 1) * (ROWS + 1) * 2);
  const triangles = new Uint32Array(COLUMNS * ROWS * 6);
  let p = 0;
  let t = 0;
  for (let row = 0; row <= ROWS; row++) {
    for (let column = 0; column <= COLUMNS; column++) {
      points[p++] = (column / COLUMNS) * 2 - 1;
      points[p++] = row / ROWS;
      if (row === ROWS || column === COLUMNS) continue;
      const a = row * (COLUMNS + 1) + column;
      const b = a + COLUMNS + 1;
      triangles.set([a, a + 1, b, a + 1, b + 1, b], t);
      t += 6;
    }
  }
  return { points, triangles };
}

const easeOut = (t: number) => 1 - (1 - t) ** 4;

export interface TeaScene {
  setLight(light: Light): void;
  /** Vị trí con trỏ, từ -1 đến 1 theo mỗi chiều. */
  lookAt(x: number, y: number): void;
  dispose(): void;
}

/** Dựng cảnh lên canvas. Báo lỗi nếu trình duyệt không có WebGL2. */
export function createTeaScene(canvas: HTMLCanvasElement, firstLight: Light, still: boolean): TeaScene {
  // Ưu tiên card tiết kiệm điện, nhường card rời cho mô hình ngôn ngữ
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: true, powerPreference: 'low-power' });
  if (!gl) throw new Error('Trình duyệt không hỗ trợ WebGL2');

  const sky = compile(gl, SKY_VERTEX, SKY_FRAGMENT);
  const land = compile(gl, LAND_VERTEX, LAND_FRAGMENT);
  const mesh = gridMesh();
  const skyArray = gl.createVertexArray();
  const landArray = gl.createVertexArray();
  const pointBuffer = gl.createBuffer();
  const triangleBuffer = gl.createBuffer();
  gl.bindVertexArray(landArray);
  gl.bindBuffer(gl.ARRAY_BUFFER, pointBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.points, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, triangleBuffer);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.triangles, gl.STATIC_DRAW);

  const locations = new Map<string, WebGLUniformLocation | null>();
  const locate = (program: WebGLProgram, key: string, name: string) => {
    const id = key + name;
    if (!locations.has(id)) locations.set(id, gl.getUniformLocation(program, name));
    return locations.get(id) ?? null;
  };

  let light = firstLight;
  let from = firstLight;
  let target = firstLight;
  let relitAt = -Infinity;
  const pointer = { x: 0, y: 0 };
  const view = { x: 0, y: 0 };
  let quality = 1;
  let slowFrames = 0;
  let frame = 0;
  let lastDraw = 0;
  const startedAt = performance.now();

  const resize = () => {
    const ratio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO) * quality;
    const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
    const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (canvas.width === width && canvas.height === height) return;
    canvas.width = width;
    canvas.height = height;
  };

  const draw = (now: number) => {
    resize();
    const seconds = (now - startedAt) / 1000;
    const intro = still ? 1 : easeOut(Math.min(seconds / INTRO_SECONDS, 1));
    const relight = still ? 1 : Math.min((now - relitAt) / 1000 / RELIGHT_SECONDS, 1);
    light = blend(from, target, relight);
    view.x += (pointer.x - view.x) * 0.045;
    view.y += (pointer.y - view.y) * 0.045;

    const aspect = canvas.width / canvas.height;
    const lensY = 0.52;
    const time = still ? 12 : seconds + 12;
    const sway = Math.sin(time * 0.11) * 0.35;
    const camera = [view.x * 1.5 + sway, 7.4 - (1 - intro) * 3.6 - view.y * 0.5, 0];

    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    for (const [key, program] of [
      ['sky', sky],
      ['land', land],
    ] as const) {
      const at = (name: string) => locate(program, key, name);
      gl.useProgram(program);
      gl.uniform1f(at('uTime'), time);
      gl.uniform3fv(at('uCamera'), camera);
      gl.uniform2f(at('uTilt'), view.x * -0.035, -0.015 + view.y * 0.012);
      gl.uniform2f(at('uLens'), lensY * aspect, lensY);
      gl.uniform3fv(at('uSkyTop'), light.skyTop);
      gl.uniform3fv(at('uSkyLow'), light.skyLow);
      gl.uniform3fv(at('uSun'), light.sun);
      gl.uniform3fv(at('uSunDir'), unit(light.sunDir));
      gl.uniform1f(at('uNight'), light.night);
      if (key === 'sky') {
        gl.disable(gl.DEPTH_TEST);
        gl.bindVertexArray(skyArray);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      } else {
        gl.uniform3fv(at('uLeaf'), light.leaf);
        gl.uniform3fv(at('uShade'), light.shade);
        gl.uniform1f(at('uMist'), light.mist + (1 - intro) * 1.4);
        gl.enable(gl.DEPTH_TEST);
        gl.bindVertexArray(landArray);
        gl.drawElements(gl.TRIANGLES, mesh.triangles.length, gl.UNSIGNED_INT, 0);
      }
    }
  };

  const keepSmooth = (elapsed: number) => {
    // Khoảng nghỉ dài là do chuyển tab, không phải do máy chậm
    slowFrames = elapsed > SLOW_FRAME_MS && elapsed < 1000 ? slowFrames + 1 : Math.max(0, slowFrames - 1);
    if (slowFrames > 20 && quality > 0.5) {
      quality *= 0.75;
      slowFrames = 0;
    }
  };

  const loop = (now: number) => {
    frame = requestAnimationFrame(loop);
    const elapsed = now - lastDraw;
    if (elapsed < FRAME_MS - 2) return;
    if (lastDraw > 0) keepSmooth(elapsed);
    lastDraw = now;
    draw(now);
  };

  const redrawStill = () => draw(performance.now());
  const observer = new ResizeObserver(() => still && redrawStill());
  observer.observe(canvas);
  if (still) redrawStill();
  else frame = requestAnimationFrame(loop);

  return {
    setLight(next) {
      from = light;
      target = next;
      relitAt = performance.now();
      if (still) redrawStill();
    },
    lookAt(x, y) {
      pointer.x = x;
      pointer.y = y;
    },
    dispose() {
      cancelAnimationFrame(frame);
      observer.disconnect();
      gl.deleteProgram(sky);
      gl.deleteProgram(land);
      gl.deleteBuffer(pointBuffer);
      gl.deleteBuffer(triangleBuffer);
      gl.deleteVertexArray(skyArray);
      gl.deleteVertexArray(landArray);
    },
  };
}
