import { useRef, useState } from 'react';
import Pressable from '@/components/beui/Pressable';
import LeafOutline from '@/components/LeafOutline';
import { useApp } from '@/context/useApp';
import { IMAGE_ACCEPT, imageProblem, makePreview, withType } from '@/services/imageFile';

export default function ImageUploader() {
  const { dispatch } = useApp();
  const fileRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const processFile = async (file: File | undefined) => {
    if (!file) return;
    const problem = imageProblem(file);
    if (problem) {
      dispatch({ type: 'SET_DETECT_ERROR', payload: problem });
      return;
    }
    try {
      const url = await makePreview(file);
      dispatch({ type: 'SET_UPLOADED_IMAGE', payload: { url, name: file.name, file: withType(file) } });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Không mở được ảnh này.';
      dispatch({ type: 'SET_DETECT_ERROR', payload: message });
    }
  };

  return (
    <>
      <Pressable
        whileTap={{ scale: 0.985 }}
        onClick={() => fileRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void processFile(e.dataTransfer.files[0]);
        }}
        className={`group flex min-h-80 w-full flex-col items-center justify-center rounded-3xl px-6 py-8 text-center text-side-text transition-colors sm:min-h-[27rem] ${
          dragging ? 'bg-side-active' : 'bg-side hover:bg-side-hover'
        }`}
      >
        <LeafOutline
          className={`w-full max-w-md transition-transform duration-500 ease-out ${
            dragging ? '-rotate-3 scale-110' : '-rotate-12 group-hover:-rotate-6 group-hover:scale-105'
          }`}
        />
        <span className="mt-6 rounded-full bg-bud px-6 py-3 font-semibold text-ink">Chọn ảnh lá chè</span>
        <span className="mt-3 text-sm text-side-muted">hoặc kéo thả vào đây. JPG, PNG hoặc WEBP, tối đa 10MB</span>
      </Pressable>
      <input
        ref={fileRef}
        type="file"
        accept={IMAGE_ACCEPT}
        className="hidden"
        onChange={(e) => {
          void processFile(e.target.files?.[0]);
          e.target.value = '';
        }}
      />
    </>
  );
}
