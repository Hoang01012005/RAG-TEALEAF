import { useEffect, useRef, useState } from 'react';
import TeaHills from '@/components/TeaHills';
import { lightFor } from '@/scene/light';
import { createTeaScene, type TeaScene as Scene } from '@/scene/teaScene';

/** Nương chè 3D phủ nền. Máy không có WebGL2 thì hiện tranh vẽ phẳng. */
export default function TeaScene({ dark, still }: { dark: boolean; still: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sceneRef = useRef<Scene | null>(null);
  const darkRef = useRef(dark);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const fail = () => setFailed(true);
    const onPointerMove = (e: PointerEvent) =>
      sceneRef.current?.lookAt((e.clientX / window.innerWidth) * 2 - 1, (e.clientY / window.innerHeight) * 2 - 1);
    try {
      sceneRef.current = createTeaScene(canvas, lightFor(darkRef.current, new Date().getHours()), still);
    } catch (err) {
      console.warn('Không dựng được cảnh 3D, dùng tranh phẳng.', err);
      fail();
      return;
    }
    canvas.addEventListener('webglcontextlost', fail);
    window.addEventListener('pointermove', onPointerMove);
    return () => {
      canvas.removeEventListener('webglcontextlost', fail);
      window.removeEventListener('pointermove', onPointerMove);
      sceneRef.current?.dispose();
      sceneRef.current = null;
    };
  }, [still]);

  useEffect(() => {
    if (darkRef.current === dark) return;
    darkRef.current = dark;
    sceneRef.current?.setLight(lightFor(dark, new Date().getHours()));
  }, [dark]);

  return (
    <div className="fixed inset-0 bg-hill-sky" aria-hidden="true">
      {failed ? <TeaHills className="absolute inset-x-0 bottom-0 h-3/5 w-full" /> : <canvas ref={canvasRef} className="h-full w-full" />}
      <div className="scene-scrim absolute inset-0" />
    </div>
  );
}
