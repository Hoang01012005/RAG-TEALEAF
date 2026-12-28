import { AlertTriangle, ArrowLeft, Eye, MessageSquare, RefreshCw } from 'lucide-react';
import Reveal from '@/components/beui/Reveal';
import { Badge, Button, ConfidenceBar, Notice, type Tone } from '@/components/ui';
import { useApp } from '@/context/useApp';
import { DEFAULT_IMAGE_QUESTION } from '@/data/questions';
import { morph } from '@/services/morph';
import { toImageDiagnosis } from '@/services/predictionMapper';
import type { DetectionRecord, DiseasePrediction, VerificationStatus } from '@/types';

const SEVERITY: Record<DiseasePrediction['severity'], { label: string; tone: Tone }> = {
  low: { label: 'Nguy cơ thấp', tone: 'good' },
  medium: { label: 'Nguy cơ trung bình', tone: 'warning' },
  high: { label: 'Nguy cơ cao', tone: 'danger' },
};

/** Chỉ hiện nhãn khi có điều người xem cần biết. */
const VERIFICATION: Partial<Record<VerificationStatus, { label: string; tone: Tone }>> = {
  verified: { label: 'Đã đối chiếu bằng Vision AI', tone: 'good' },
  vlm_corrected: { label: 'Vision AI đã sửa kết quả', tone: 'warning' },
  uncertain: { label: 'Chưa rõ thuộc nhóm nào', tone: 'warning' },
  low_confidence: { label: 'Độ tin cậy thấp, nên chụp lại', tone: 'warning' },
};

export default function DiseaseDetectionResult({ record }: { record: DetectionRecord }) {
  const { dispatch } = useApp();
  const { prediction } = record;
  const isTeaLeaf = prediction.isTeaLeaf !== false;
  const goBack = () => morph(() => dispatch({ type: 'CLEAR_ACTIVE_DETECTION' }));

  return (
    <div className="space-y-8">
      <button
        type="button"
        onClick={goBack}
        className="group inline-flex items-center gap-1.5 text-sm text-muted transition-colors hover:text-text"
      >
        <ArrowLeft className="h-4 w-4 transition-transform duration-200 group-hover:-translate-x-1" />
        Nhận diện lá khác
      </button>

      <div className="grid grid-cols-1 gap-6 md:grid-cols-[minmax(0,5fr)_minmax(0,6fr)] md:gap-10">
        <figure>
          <img
            src={record.imageUrl}
            alt={`Ảnh đã gửi: ${record.imageName}`}
            className="max-h-[32rem] w-full rounded-3xl object-cover [view-transition-name:leaf]"
          />
          <figcaption className="mt-2 text-xs tabular-nums text-muted">
            {new Date(record.createdAt).toLocaleString('vi-VN')}
          </figcaption>
        </figure>
        {isTeaLeaf ? <Verdict prediction={prediction} /> : <Rejected prediction={prediction} onRetry={goBack} />}
      </div>

      {isTeaLeaf && <DiseaseNotes prediction={prediction} />}
    </div>
  );
}

function Rejected({ prediction, onRetry }: { prediction: DiseasePrediction; onRetry: () => void }) {
  return (
    <div className="space-y-4">
      <h1 className="text-4xl sm:text-5xl">{prediction.diseaseName}</h1>
      <p className="text-[15px] leading-relaxed text-muted">{prediction.description}</p>
      <Button icon={RefreshCw} onClick={onRetry}>
        Chọn ảnh lá chè khác
      </Button>
    </div>
  );
}

function Verdict({ prediction: p }: { prediction: DiseasePrediction }) {
  const { sendMessage, state } = useApp();
  const status = p.verificationStatus ?? 'cv_only';
  const verification = VERIFICATION[status];
  const severity = SEVERITY[p.severity];
  const votes = p.perModelVotes ?? [];
  const alternatives = p.alternatives ?? [];

  const askAssistant = () => {
    const diagnosis = toImageDiagnosis(p);
    // Chỉ nêu tên bệnh khi mô hình đủ chắc chắn; nếu không, để trợ lý đưa dấu hiệu của từng khả năng
    const isConfident = diagnosis !== undefined && !p.isHealthy && status !== 'low_confidence';
    sendMessage({
      text: isConfident
        ? `Lá chè của tôi được nhận diện là ${p.diseaseName}. Hãy tư vấn triệu chứng, thời điểm phát sinh và cách xử lý.`
        : DEFAULT_IMAGE_QUESTION,
      diagnosis,
      newConversation: true,
    });
  };

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-4xl sm:text-5xl">{p.diseaseName}</h1>
        <p className="mt-1 text-sm italic text-muted">{p.scientificName}</p>
        <div className="mt-3 flex flex-wrap gap-2">
          {!p.isHealthy && status !== 'uncertain' && <Badge tone={severity.tone}>{severity.label}</Badge>}
          {verification && <Badge tone={verification.tone}>{verification.label}</Badge>}
        </div>
      </div>

      <ConfidenceBar value={p.confidence} label={`Độ tin cậy, ${p.modelDisplayName ?? 'mô hình ảnh'}`} />
      {alternatives.length > 0 && (
        <p className="text-[13px] leading-relaxed text-muted">
          Khả năng khác: {alternatives.map((a) => `${a.diseaseName} (${Math.round(a.confidence * 100)}%)`).join(', ')}.
        </p>
      )}

      {votes.length > 0 && (
        <section className="space-y-3 rounded-xl border border-border bg-card p-4">
          <h2 className="text-base">Từng mô hình nói gì</h2>
          {votes.map((vote) => (
            <ConfidenceBar key={vote.modelId} value={vote.confidence} label={`${vote.modelName}: ${vote.diseaseName}`} />
          ))}
        </section>
      )}

      {status === 'vlm_corrected' && p.cvDiseaseName && (
        <Notice icon={AlertTriangle}>
          Mô hình ảnh ban đầu dự đoán {p.cvDiseaseName}, sau đó {p.vlmModelUsed ?? 'Vision AI'} sửa thành {p.diseaseName}.
        </Notice>
      )}
      {p.visualObservation && (
        <Notice icon={Eye}>
          <strong className="font-semibold">Quan sát trên ảnh:</strong> {p.visualObservation}
        </Notice>
      )}
      {p.verificationReason && <p className="text-[13px] leading-relaxed text-muted">{p.verificationReason}</p>}

      <div>
        <Button icon={MessageSquare} onClick={askAssistant} disabled={state.sending}>
          Hỏi cách xử lý
        </Button>
        <p className="mt-2.5 text-[13px] leading-relaxed text-muted">
          Kết quả chỉ để tham khảo, nên đối chiếu với dấu hiệu trên cây trước khi dùng thuốc.
        </p>
      </div>
    </div>
  );
}

function DiseaseNotes({ prediction: p }: { prediction: DiseasePrediction }) {
  const sections = [
    { title: 'Dấu hiệu', items: p.symptoms },
    { title: 'Nguyên nhân', items: p.causes },
    { title: 'Cách xử lý', items: p.treatment },
    { title: 'Phòng ngừa', items: p.prevention },
  ].filter((section) => section.items.length > 0);

  return (
    <section className="border-t border-border pt-7">
      <h2 className="text-xl">Thông tin chung</h2>
      <p className="mt-2 max-w-[70ch] text-[15px] leading-relaxed">{p.description}</p>
      <div className="mt-6 grid grid-cols-1 gap-x-10 gap-y-7 md:grid-cols-2">
        {sections.map((section, i) => (
          <Reveal key={section.title} index={i}>
            <h3 className="mb-2 text-base">{section.title}</h3>
            <ul className="list-disc space-y-1.5 pl-5 text-sm leading-relaxed marker:text-primary">
              {section.items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </Reveal>
        ))}
      </div>
      {sections.length > 0 && (
        <p className="mt-6 text-[13px] text-muted">
          Phần này là kiến thức tóm tắt soạn sẵn, không trích từ tài liệu. Bấm "Hỏi cách xử lý" để xem câu trả lời có ghi nguồn.
        </p>
      )}
    </section>
  );
}
