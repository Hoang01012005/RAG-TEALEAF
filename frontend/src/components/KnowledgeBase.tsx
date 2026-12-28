import { AlertCircle } from 'lucide-react';
import Reveal from '@/components/beui/Reveal';
import DocumentCover from '@/components/DocumentCover';
import { Notice, PageHeader } from '@/components/ui';
import { useApp } from '@/context/useApp';

/** Các chủ đề của kho tài liệu, theo thứ tự hay hỏi, kèm một câu hỏi mẫu. */
const TOPICS: { id: string; label: string; question: string }[] = [
  { id: 'disease', label: 'Bệnh hại', question: 'Bệnh phồng lá phòng trừ thế nào?' },
  { id: 'pest', label: 'Sâu, rầy, nhện', question: 'Nhện đỏ nâu có dấu hiệu gì?' },
  { id: 'pesticide_safety', label: 'Dùng thuốc an toàn', question: 'Nguyên tắc 4 đúng khi phun thuốc là gì?' },
  { id: 'care_prevention', label: 'Chăm sóc chè kinh doanh', question: 'Đốn phớt và đốn lửng khác nhau thế nào?' },
  { id: 'cultivation', label: 'Trồng và chè con', question: 'Mật độ trồng chè là bao nhiêu?' },
  { id: 'processing', label: 'Bảo quản, chế biến', question: 'Chè búp tươi bảo quản được bao lâu?' },
];

export default function KnowledgeBase() {
  const { state, loadKnowledge, sendMessage } = useApp();
  const { knowledge, knowledgeError } = state;

  const ask = (question: string) => sendMessage({ text: question, newConversation: true });

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="mx-auto max-w-5xl space-y-12 px-4 py-8 sm:px-8 sm:py-10">
        <PageHeader title="Tài liệu tra cứu">
          Mọi câu trả lời đều dựa vào các tài liệu dưới đây. Điều gì tài liệu không ghi, Tea Leaf AI sẽ nói là không có.
        </PageHeader>

        {knowledgeError && (
          <Notice
            tone="danger"
            icon={AlertCircle}
            action={
              <button type="button" onClick={loadKnowledge} className="shrink-0 font-semibold underline hover:no-underline">
                Thử lại
              </button>
            }
          >
            {knowledgeError}
          </Notice>
        )}
        {!knowledge && !knowledgeError && <p className="text-sm text-muted">Đang tải danh mục tài liệu…</p>}

        {knowledge && (
          <>
            <ul className="grid grid-cols-1 gap-x-10 gap-y-8 lg:grid-cols-2">
              {knowledge.documents.map((doc, i) => (
                <Reveal as="li" key={doc.id} index={i} className="flex gap-5">
                  <DocumentCover seed={i} pages={doc.pages} />
                  <div className="min-w-0">
                    <h2 className="text-lg leading-snug">{doc.title}</h2>
                    <p className="mt-1 text-[13px] text-muted">{doc.type}</p>
                    <p className="mt-2 text-sm leading-relaxed text-text/85">{doc.description}</p>
                  </div>
                </Reveal>
              ))}
            </ul>

            <section>
              <h2 className="text-2xl">Hỏi được những gì</h2>
              <ul className="mt-3 grid grid-cols-1 gap-x-8 sm:grid-cols-2">
                {TOPICS.filter((topic) => knowledge.topics[topic.id]).map((topic, i) => (
                  <Reveal as="li" key={topic.id} index={i} className="border-t border-border py-4">
                    <div className="flex items-baseline justify-between gap-3">
                      <h3 className="text-lg">{topic.label}</h3>
                      <span className="shrink-0 text-xs tabular-nums text-muted">{knowledge.topics[topic.id]} mục</span>
                    </div>
                    <button
                      type="button"
                      disabled={state.sending}
                      onClick={() => ask(topic.question)}
                      className="mt-1 text-left text-sm text-primary hover:underline disabled:opacity-50"
                    >
                      {topic.question}
                    </button>
                  </Reveal>
                ))}
              </ul>
            </section>
          </>
        )}
      </div>
    </div>
  );
}
