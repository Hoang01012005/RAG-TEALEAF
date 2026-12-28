import { AlertCircle, Loader2, ScanLine } from 'lucide-react';
import { motion } from 'motion/react';
import { EASE_OUT } from '@/components/beui/ease';
import Pill from '@/components/beui/Pill';
import Pressable from '@/components/beui/Pressable';
import Reveal from '@/components/beui/Reveal';
import Swap from '@/components/beui/Swap';
import DiseaseDetectionResult from '@/components/DiseaseDetectionResult';
import ImageUploader from '@/components/ImageUploader';
import { Button, Notice, PageHeader } from '@/components/ui';
import { useApp } from '@/context/useApp';
import { morph } from '@/services/morph';
import type { CvModelId, DetectionRecord } from '@/types';

const MODELS: { id: CvModelId; label: string; hint: string }[] = [
  { id: 'ensemble', label: 'Cả ba mô hình', hint: 'Kết hợp ba mô hình, nên dùng' },
  { id: 'densenet121', label: 'DenseNet121', hint: 'Chỉ dùng DenseNet121' },
  { id: 'resnet50', label: 'ResNet50', hint: 'Chỉ dùng ResNet50' },
  { id: 'vit_b16', label: 'ViT-B/16', hint: 'Chỉ dùng ViT-B/16' },
];

const TIPS = [
  'Chụp một lá, để lá chiếm phần lớn khung hình.',
  'Dùng ánh sáng tự nhiên, tránh bóng tay và rung mờ.',
  'Thấy rõ vết bệnh, chụp cả mặt dưới nếu nghi có rầy hoặc nhện.',
];

export default function DetectionPanel() {
  const { state } = useApp();
  const active = state.detections.find((d) => d.id === state.activeDetectionId);

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="mx-auto max-w-5xl px-4 py-8 sm:px-8 sm:py-10">
        {active ? <DiseaseDetectionResult record={active} /> : <NewDetection />}
      </div>
    </div>
  );
}

function NewDetection() {
  const { state, dispatch } = useApp();
  return (
    <div className="space-y-7">
      <PageHeader title="Nhận diện bệnh trên lá chè">
        Gửi ảnh một lá chè, hệ thống so với 7 nhóm: 6 loại sâu bệnh và lá khỏe. Ảnh không phải lá chè sẽ bị từ chối, nhưng lá của
        cây rất giống chè vẫn có thể bị nhận nhầm.
      </PageHeader>

      <div className="grid grid-cols-1 gap-6 md:grid-cols-[minmax(0,1fr)_16rem] md:gap-8">
        <div className="space-y-4">
          {state.uploadedImage ? <UploadedImage /> : <ImageUploader />}
          {state.detectError && (
            <Notice tone="danger" icon={AlertCircle}>
              {state.detectError}
            </Notice>
          )}
        </div>
        <aside className="space-y-6">
          <fieldset disabled={state.detecting}>
            <legend className="mb-2 text-base font-semibold">Mô hình</legend>
            <div className="space-y-1">
              {MODELS.map((model) => (
                <label
                  key={model.id}
                  className="relative isolate flex cursor-pointer items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm transition-colors hover:bg-hover has-[:checked]:font-medium has-[:checked]:hover:bg-transparent"
                  title={model.hint}
                >
                  {state.selectedModel === model.id && <Pill group="cv-model" className="rounded-lg bg-primary-soft" />}
                  <input
                    type="radio"
                    name="model"
                    checked={state.selectedModel === model.id}
                    onChange={() => dispatch({ type: 'SET_SELECTED_MODEL', payload: model.id })}
                    className="h-4 w-4 accent-primary"
                  />
                  {model.label}
                </label>
              ))}
            </div>
          </fieldset>
          <section>
            <h2 className="mb-2 text-base">Chụp sao cho rõ</h2>
            <ul className="list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-muted marker:text-primary">
              {TIPS.map((tip) => (
                <li key={tip}>{tip}</li>
              ))}
            </ul>
          </section>
        </aside>
      </div>

      {state.detections.length > 0 && <DetectionHistory detections={state.detections} />}
    </div>
  );
}

function UploadedImage() {
  const { state, dispatch, runDetection } = useApp();
  const image = state.uploadedImage;
  if (!image) return null;
  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.96 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.4, ease: EASE_OUT }}
      className="space-y-3"
    >
      <div className="relative h-80 overflow-hidden rounded-3xl bg-side [view-transition-name:leaf] sm:h-[27rem]">
        <img
          src={image.url}
          alt={image.name}
          className={`h-full w-full object-contain transition-[filter] duration-500 ${
            state.detecting ? 'brightness-[0.45] saturate-50' : ''
          }`}
        />
        {state.detecting && (
          <img src={image.url} alt="" className="scan-light absolute inset-0 h-full w-full object-contain brightness-110" />
        )}
      </div>
      <div className="flex flex-wrap gap-2">
        <Button className="flex-1" onClick={runDetection} disabled={state.detecting}>
          <Swap id={state.detecting ? 'busy' : 'ready'}>
            {state.detecting ? <Loader2 className="h-4 w-4 animate-spin" /> : <ScanLine className="h-4 w-4" />}
          </Swap>
          {state.detecting ? 'Đang nhận diện…' : 'Nhận diện lá này'}
        </Button>
        <Button
          variant="outline"
          disabled={state.detecting}
          onClick={() => dispatch({ type: 'SET_UPLOADED_IMAGE', payload: null })}
        >
          Chọn ảnh khác
        </Button>
      </div>
    </motion.div>
  );
}

function DetectionHistory({ detections }: { detections: DetectionRecord[] }) {
  const { state, dispatch } = useApp();

  /** Ảnh nhỏ vừa bấm phóng to thành ảnh lớn ở trang kết quả. */
  const open = (id: string, card: HTMLElement) => {
    // Đang có ảnh chờ nhận diện thì tên `leaf` đã được dùng, không đặt trùng
    if (!state.uploadedImage) card.querySelector('img')?.style.setProperty('view-transition-name', 'leaf');
    morph(() => dispatch({ type: 'OPEN_DETECTION', payload: id }));
  };

  return (
    <section>
      <h2 className="mb-3 text-xl">Lá đã kiểm tra</h2>
      <ul className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4">
        {detections.map((d, i) => (
          <Reveal as="li" key={d.id} index={i}>
            <Pressable
              whileHover={{ y: -4 }}
              whileTap={{ y: 0, scale: 0.98 }}
              onClick={(e) => open(d.id, e.currentTarget)}
              className="group w-full text-left"
            >
              <img src={d.imageUrl} alt="" className="aspect-[4/3] w-full rounded-xl object-cover" />
              <span className="mt-2 block text-sm font-medium leading-snug group-hover:text-primary group-hover:underline">
                {d.prediction.diseaseName}
              </span>
              <span className="text-xs tabular-nums text-muted">
                {d.prediction.isTeaLeaf === false ? '' : `${Math.round(d.prediction.confidence * 100)}%, `}
                {new Date(d.createdAt).toLocaleDateString('vi-VN')}
              </span>
            </Pressable>
          </Reveal>
        ))}
      </ul>
    </section>
  );
}
