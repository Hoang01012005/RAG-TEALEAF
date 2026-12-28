import { useState } from 'react';
import { AlertTriangle, Check, CircleHelp, Copy, Info, Quote, type LucideIcon } from 'lucide-react';
import { TeaBudMark } from '@/components/AppLogo';
import { EASE_OUT } from '@/components/beui/ease';
import Pressable from '@/components/beui/Pressable';
import Swap from '@/components/beui/Swap';
import MessageContent from '@/components/MessageContent';
import SourceReferences from '@/components/SourceReferences';
import { Badge, ConfidenceBar, Notice } from '@/components/ui';
import type { AnswerType, DetectionSummary, Message } from '@/types';

/** Nhãn cho những câu trả lời không phải câu trả lời thông thường. */
const ANSWER_BADGES: Partial<Record<AnswerType, { label: string; icon: LucideIcon }>> = {
  excerpt: { label: 'Trích từ tài liệu', icon: Quote },
  clarify: { label: 'Cần thêm thông tin', icon: CircleHelp },
  no_evidence: { label: 'Tài liệu không có', icon: Info },
};

interface Props {
  message: Message;
  /** Có giá trị ở tin nhắn cuối cùng: bấm vào câu gợi ý để hỏi tiếp. */
  onAsk?: (question: string) => void;
}

export default function MessageBubble({ message, onAsk }: Props) {
  return message.role === 'user' ? <UserMessage message={message} /> : <AssistantMessage message={message} onAsk={onAsk} />;
}

function UserMessage({ message }: { message: Message }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[82%] overflow-hidden rounded-2xl rounded-br-md bg-primary text-[15px] text-on-primary dark:bg-primary-soft dark:text-text">
        {message.imagePreview && (
          <img src={message.imagePreview} alt="Ảnh lá chè đã gửi" className="max-h-64 w-full object-cover" />
        )}
        <p className="whitespace-pre-wrap break-words px-4 py-2.5 leading-7">{message.content}</p>
      </div>
    </div>
  );
}

function DetectionCard({ detection }: { detection: DetectionSummary }) {
  return (
    <div className="max-w-md rounded-xl border border-border bg-card p-4">
      <p className="mb-3 text-lg font-semibold leading-snug text-text">{detection.diseaseName}</p>
      <ConfidenceBar value={detection.confidence} label={`Độ tin cậy, ${detection.modelName}`} />
      <p className="mt-3 text-[13px] leading-relaxed text-muted">{detection.caution}</p>
    </div>
  );
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  const Icon = copied ? Check : Copy;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Trình duyệt chặn bộ nhớ tạm thì thôi, người dùng vẫn bôi đen để chép được
    }
  };
  return (
    <button
      type="button"
      onClick={() => void copy()}
      className="relative mt-2 inline-flex items-center gap-1.5 text-xs text-muted transition hover:text-text focus-visible:opacity-100 md:opacity-0 md:group-hover:opacity-100"
    >
      <Swap id={copied ? 'copied' : 'copy'}>
        <Icon className={`h-3.5 w-3.5 ${copied ? 'text-primary' : ''}`} />
      </Swap>
      {copied ? 'Đã sao chép' : 'Sao chép'}
    </button>
  );
}

function AssistantMessage({ message, onAsk }: Props) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [focusedSource, setFocusedSource] = useState<number | null>(null);
  const sources = message.sources ?? [];
  const badge = message.answerType && ANSWER_BADGES[message.answerType];
  // Backend đã ghi rõ cảnh báo trong nội dung thì không lặp lại ở khung bên dưới
  const warnings = message.content.includes('đã bị loại khỏi danh mục') ? [] : message.warnings ?? [];

  const toggleSources = (open: boolean) => {
    setSourcesOpen(open);
    setFocusedSource(null);
  };
  const showSource = (index: number) => {
    setSourcesOpen(true);
    setFocusedSource(index);
  };

  return (
    <div className="group flex items-start gap-3">
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-side text-bud">
        <TeaBudMark />
      </div>
      <div className="min-w-0 flex-1 pt-1">
        {badge && (
          <div className="mb-1.5">
            <Badge icon={badge.icon}>{badge.label}</Badge>
          </div>
        )}
        {message.resolvedQuestion && message.answerType !== 'clarify' && (
          <p className="mb-1 text-[13px] text-muted">Hiểu là: {message.resolvedQuestion}</p>
        )}
        {message.detection ? (
          <DetectionCard detection={message.detection} />
        ) : (
          <div className="space-y-1.5 break-words text-[15px] text-text">
            <MessageContent content={message.content} onCite={sources.length > 0 ? showSource : undefined} />
          </div>
        )}

        {warnings.length > 0 && (
          <div className="mt-3">
            <Notice icon={AlertTriangle}>
              Tài liệu năm 2013 có nêu {warnings.join(', ')}. Hoạt chất này đã bị loại khỏi danh mục thuốc được phép sử dụng tại
              Việt Nam từ năm 2017, không nên dùng.
            </Notice>
          </div>
        )}
        {sources.length > 0 && (
          <SourceReferences sources={sources} open={sourcesOpen} onToggle={toggleSources} focused={focusedSource} />
        )}
        {onAsk && message.suggestions && message.suggestions.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-2" aria-label="Câu hỏi gợi ý">
            {message.suggestions.map((question, i) => (
              <Pressable
                key={question}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0, transition: { duration: 0.35, ease: EASE_OUT, delay: 0.15 + i * 0.06 } }}
                whileTap={{ scale: 0.96 }}
                onClick={() => onAsk(question)}
                className="rounded-full border border-border bg-card px-3.5 py-1.5 text-left text-[13px] text-text transition-colors hover:border-primary/60 hover:text-primary"
              >
                {question}
              </Pressable>
            ))}
          </div>
        )}
        {!message.detection && <CopyButton text={message.content} />}
      </div>
    </div>
  );
}
