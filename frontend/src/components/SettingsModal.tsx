import { useEffect, useState } from 'react';
import { Trash2, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { EASE_OUT, SPRING_PANEL } from '@/components/beui/ease';
import Switch from '@/components/beui/Switch';
import { Button, IconButton } from '@/components/ui';
import { useApp } from '@/context/useApp';

export default function SettingsModal() {
  const { state } = useApp();
  return <AnimatePresence>{state.settingsOpen && <SettingsDialog key="settings" />}</AnimatePresence>;
}

function SettingsDialog() {
  const { state, dispatch } = useApp();
  const [confirming, setConfirming] = useState(false);
  const close = () => dispatch({ type: 'SET_SETTINGS_OPEN', payload: false });
  const isEmpty = state.conversations.length === 0 && state.detections.length === 0;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') dispatch({ type: 'SET_SETTINGS_OPEN', payload: false });
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [dispatch]);

  const clearAll = () => {
    dispatch({ type: 'CLEAR_ALL_DATA' });
    close();
  };

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0, pointerEvents: 'none' }}
      transition={{ duration: 0.18, ease: EASE_OUT }}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 px-4 backdrop-blur-sm"
      onClick={close}
    >
      <motion.div
        initial={{ y: 24, scale: 0.96 }}
        animate={{ y: 0, scale: 1 }}
        exit={{ y: 16, scale: 0.98, transition: { duration: 0.18, ease: EASE_OUT } }}
        transition={SPRING_PANEL}
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-title"
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-md rounded-2xl border border-border bg-card p-6 shadow-xl"
      >
        <div className="mb-5 flex items-center justify-between">
          <h2 id="settings-title" className="text-xl">
            Cài đặt
          </h2>
          <IconButton icon={X} label="Đóng cài đặt" onClick={close} autoFocus />
        </div>

        <div className="mb-6 flex items-start justify-between gap-4 border-b border-border pb-5">
          <div>
            <p id="motion-title" className="text-base font-semibold text-text">
              Hiệu ứng chuyển động
            </p>
            <p id="motion-note" className="mt-1 text-sm leading-relaxed text-muted">
              Sương trôi, nương chè nghiêng theo chuột và hiệu ứng khi bấm nút, đổi trang. Tắt đi nếu thấy chóng mặt hoặc máy
              chậm.
            </p>
          </div>
          <Switch
            checked={state.motion}
            onChange={() => dispatch({ type: 'TOGGLE_MOTION' })}
            labelledBy="motion-title"
            describedBy="motion-note"
          />
        </div>

        <h3 className="text-base">Dữ liệu trên máy này</h3>
        <p className="mt-1 text-sm leading-relaxed text-muted">
          Đang lưu {state.conversations.length} hội thoại và {state.detections.length} lá đã kiểm tra. Dữ liệu chỉ nằm trong
          trình duyệt.
        </p>
        {confirming ? (
          <motion.div
            initial={{ opacity: 0, y: -6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.25, ease: EASE_OUT }}
            className="mt-3 rounded-lg border border-danger-border bg-danger-soft p-3.5"
          >
            <p className="text-sm text-danger">Xoá hết lịch sử hội thoại và nhận diện? Không lấy lại được.</p>
            <div className="mt-3 flex gap-2">
              <Button variant="outline" onClick={() => setConfirming(false)}>
                Giữ lại
              </Button>
              <Button variant="outline" className="!text-danger" icon={Trash2} onClick={clearAll}>
                Xoá hết
              </Button>
            </div>
          </motion.div>
        ) : (
          <Button variant="outline" icon={Trash2} className="mt-3" disabled={isEmpty} onClick={() => setConfirming(true)}>
            Xoá toàn bộ dữ liệu
          </Button>
        )}

        <h3 className="mt-6 border-t border-border pt-5 text-base">Về Tea Leaf AI</h3>
        <p className="mt-1 text-sm leading-relaxed text-muted">
          Ảnh lá được phân loại bằng DenseNet121, ResNet50 và ViT-B/16. Câu trả lời do mô hình ngôn ngữ viết từ tài liệu kỹ thuật
          chè xanh, có kiểm tra số liệu và ghi nguồn.
        </p>
      </motion.div>
    </motion.div>
  );
}
