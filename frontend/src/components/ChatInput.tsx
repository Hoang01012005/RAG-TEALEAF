import { useEffect, useRef, useState } from 'react';
import { ArrowUp, Camera, Square, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { EASE_OUT, SPRING_SWAP } from '@/components/beui/ease';
import Pressable from '@/components/beui/Pressable';
import { IconButton } from '@/components/ui';
import { useApp } from '@/context/useApp';
import { DEFAULT_IMAGE_QUESTION, DISCLAIMER } from '@/data/questions';
import { IMAGE_ACCEPT, imageProblem, makePreview, withType } from '@/services/imageFile';

interface Attachment {
  file: File;
  preview: string;
}

/** `large`: ô hỏi ở màn hình chào, nằm giữa cảnh nương chè. */
export default function ChatInput({ large = false }: { large?: boolean }) {
  const { state, sendMessage, stopReply } = useApp();
  const [value, setValue] = useState('');
  const [attachment, setAttachment] = useState<Attachment | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [dropping, setDropping] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const textRef = useRef<HTMLTextAreaElement>(null);
  const canSend = !state.sending && (value.trim() !== '' || attachment !== null);

  // Ô nhập cao dần theo nội dung, tới mức tối đa thì cuộn. Cỡ chữ đổi theo `large` nên phải đo lại
  useEffect(() => {
    const box = textRef.current;
    if (!box) return;
    box.style.height = 'auto';
    box.style.height = `${box.scrollHeight}px`;
  }, [value, large]);

  const submit = () => {
    if (!canSend) return;
    const text = value.trim();
    if (attachment) {
      sendMessage({
        text: text || DEFAULT_IMAGE_QUESTION,
        image: attachment.preview,
        file: attachment.file,
      });
    } else {
      sendMessage({ text });
    }
    setValue('');
    setAttachment(null);
    setProblem(null);
  };

  const handleKey = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Đang ghép dấu tiếng Việt thì Enter chỉ để chốt chữ, chưa gửi
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  const attach = async (file: File | undefined) => {
    if (!file) return;
    const found = imageProblem(file);
    setProblem(found);
    if (found) return;
    try {
      setAttachment({ file: withType(file), preview: await makePreview(file) });
      textRef.current?.focus();
    } catch (err) {
      setProblem(err instanceof Error ? err.message : 'Không mở được ảnh này.');
    }
  };

  // Thả ảnh vào bất cứ đâu trên màn hình chat cũng được, không cần trúng ô nhập
  useEffect(() => {
    const hasFile = (e: DragEvent) => e.dataTransfer?.types.includes('Files') ?? false;
    const onDragOver = (e: DragEvent) => {
      if (!hasFile(e)) return;
      e.preventDefault();
      setDropping(!state.sending);
    };
    const onDragLeave = (e: DragEvent) => {
      if (e.relatedTarget === null) setDropping(false);
    };
    const onDrop = (e: DragEvent) => {
      if (!hasFile(e)) return;
      e.preventDefault();
      setDropping(false);
      if (!state.sending) void attach(e.dataTransfer?.files[0]);
    };
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, [state.sending]);

  const placeholder = attachment
    ? 'Hỏi gì về ảnh này? (có thể để trống)'
    : large
      ? 'Mô tả triệu chứng trên lá chè hoặc đặt câu hỏi kỹ thuật...'
      : 'Hỏi tiếp, hoặc gửi thêm ảnh lá...';

  return (
    <div className={`relative ${large ? 'px-5 sm:px-10 lg:px-14' : 'px-4 pb-3 pt-1 sm:px-6'}`}>
      <div className={large ? 'max-w-3xl' : 'mx-auto max-w-3xl'}>
        <div
          data-dropping={dropping || undefined}
          className="glass-composer relative rounded-3xl p-3 [view-transition-name:composer]"
        >
          <AnimatePresence initial={false}>
            {attachment && (
              <motion.div
                key="attachment"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: 'auto' }}
                exit={{ opacity: 0, height: 0 }}
                transition={{ duration: 0.3, ease: EASE_OUT }}
                className="overflow-hidden"
              >
                <div className="mb-2 flex items-center gap-3 rounded-2xl bg-hover p-2">
                  <motion.img
                    initial={{ scale: 0.6 }}
                    animate={{ scale: 1 }}
                    transition={SPRING_SWAP}
                    src={attachment.preview}
                    alt="Ảnh sẽ gửi"
                    className="h-14 w-14 rounded-xl object-cover"
                  />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-medium text-text">{attachment.file.name}</p>
                    <p className="text-xs text-muted">Gõ thêm câu hỏi nếu muốn, rồi bấm gửi</p>
                  </div>
                  <IconButton icon={X} label="Bỏ ảnh" onClick={() => setAttachment(null)} />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
          <textarea
            ref={textRef}
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={handleKey}
            rows={large ? 2 : 1}
            aria-label="Câu hỏi"
            placeholder={placeholder}
            className={`block max-h-40 w-full resize-none bg-transparent px-2 pt-1 text-text outline-none placeholder:text-muted ${
              large ? 'text-base leading-7 sm:text-[17px]' : 'text-[15px] leading-7'
            }`}
          />
          <div className="mt-2 flex items-center justify-between gap-3">
            <Pressable
              whileTap={{ scale: 0.96 }}
              disabled={state.sending}
              onClick={() => fileRef.current?.click()}
              className="inline-flex h-10 items-center gap-2 rounded-full bg-primary-soft px-4 text-sm font-medium text-text transition-colors hover:bg-bud/60 disabled:opacity-50"
            >
              <Camera className="h-4 w-4 text-primary" />
              Tải ảnh lá chè
            </Pressable>
            <input
              ref={fileRef}
              type="file"
              accept={IMAGE_ACCEPT}
              className="hidden"
              onChange={(e) => {
                void attach(e.target.files?.[0]);
                e.target.value = '';
              }}
            />
            {state.sending ? (
              <Pressable
                key="stop"
                initial={{ scale: 0.7, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                whileTap={{ scale: 0.88 }}
                transition={SPRING_SWAP}
                onClick={stopReply}
                aria-label="Dừng câu trả lời"
                title="Dừng câu trả lời"
                className="flex h-10 w-10 items-center justify-center rounded-full border border-border text-text transition-colors hover:bg-hover"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
              </Pressable>
            ) : (
              <Pressable
                key="send"
                initial={false}
                animate={{ scale: canSend ? 1 : 0.88 }}
                whileTap={{ scale: 0.82 }}
                transition={SPRING_SWAP}
                onClick={submit}
                disabled={!canSend}
                aria-label="Gửi câu hỏi"
                title="Gửi câu hỏi"
                className="flex h-10 w-10 items-center justify-center rounded-full bg-primary text-on-primary transition-colors duration-200 hover:bg-primary-hover disabled:bg-text/10 disabled:text-muted"
              >
                <ArrowUp className="h-5 w-5" />
              </Pressable>
            )}
          </div>
          <AnimatePresence>
            {dropping && (
              <motion.div
                key="drop"
                initial={{ opacity: 0, scale: 0.98 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.98 }}
                transition={{ duration: 0.18, ease: EASE_OUT }}
                className="pointer-events-none absolute inset-0 flex items-center justify-center gap-2 rounded-3xl bg-primary-soft text-[15px] font-medium text-text"
              >
                <Camera className="h-5 w-5 text-primary" />
                Thả ảnh lá chè vào đây
              </motion.div>
            )}
          </AnimatePresence>
        </div>
        {problem ? (
          <p role="alert" className={`mt-2 text-xs text-danger ${large ? 'w-fit rounded-lg bg-danger-soft px-3 py-1.5' : 'text-center'}`}>
            {problem}
          </p>
        ) : (
          !large && <p className="mt-2 text-center text-xs text-muted">{DISCLAIMER}</p>
        )}
      </div>
    </div>
  );
}
