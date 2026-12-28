import { useMemo, useState } from 'react';
import { ArrowUpRight, Info } from 'lucide-react';
import Pill from '@/components/beui/Pill';
import Pressable from '@/components/beui/Pressable';
import { useApp } from '@/context/useApp';
import { DISCLAIMER, suggestedQuestions } from '@/data/questions';

export function WelcomeHeading() {
  return (
    <div className="px-5 pb-6 pt-8 sm:px-10 sm:pt-[9vh] lg:px-14">
      <h1 className="text-[clamp(2.5rem,4.8vw,4.5rem)]">
        Nương chè nhà bạn đang <em>cần</em> gì?
      </h1>
      <p className="mt-3 max-w-[60ch] text-base leading-relaxed text-text sm:text-[17px]">
        Hỏi bằng lời hoặc gửi ảnh lá. Câu trả lời lấy từ tài liệu kỹ thuật và có ghi nguồn.
      </p>
    </div>
  );
}

export function WelcomeQuestions() {
  const { state, sendMessage } = useApp();
  const groups = useMemo(() => suggestedQuestions(), []);
  const [selected, setSelected] = useState(0);

  return (
    <div className="flex flex-1 flex-col px-5 pt-5 sm:px-10 lg:px-14">
      <div role="group" aria-label="Chủ đề câu hỏi gợi ý" className="glass-tabs flex w-fit rounded-full p-1">
        {groups.map((group, i) => (
          <button
            key={group.title}
            type="button"
            aria-pressed={selected === i}
            onClick={() => setSelected(i)}
            className={`relative isolate rounded-full px-4 py-1.5 text-sm font-medium transition-colors duration-200 ${
              selected === i ? 'text-ink' : 'text-cream/90 hover:bg-white/10 hover:text-cream'
            }`}
          >
            {selected === i && <Pill group="welcome-topic" className="rounded-full bg-bud" />}
            {group.title}
          </button>
        ))}
      </div>

      <ul key={selected} className="mt-3 grid max-w-3xl auto-rows-fr grid-cols-1 gap-2.5 md:grid-cols-3">
        {groups[selected].questions.map(({ text, icon: Icon }, i) => (
          <li key={text} className="animate-rise" style={{ animationDelay: `${i * 50}ms` }}>
            <Pressable
              whileHover={{ y: -4 }}
              whileTap={{ y: 0, scale: 0.98 }}
              onClick={() => sendMessage({ text })}
              disabled={state.sending}
              className="glass-card group flex h-full min-h-[4.25rem] w-full items-start gap-3 rounded-2xl p-4 text-left text-[15px] font-medium leading-snug text-text disabled:opacity-60 md:min-h-28 md:flex-col md:justify-between"
            >
              <span className="flex shrink-0 items-start justify-between md:w-full">
                <Icon className="h-5 w-5 text-primary" strokeWidth={1.6} />
                <Arrow className="hidden md:block" />
              </span>
              <span className="flex-1 [text-wrap:balance] md:flex-none">{text}</span>
              <Arrow className="md:hidden" />
            </Pressable>
          </li>
        ))}
      </ul>

      <p className="mt-auto flex items-start gap-2 pb-5 pt-10 text-[13px] text-[rgba(255,255,255,0.85)]">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" />
        {DISCLAIMER}
      </p>
    </div>
  );
}

/** Mũi tên hiện dần khi rê chuột; màn hình cảm ứng không rê được nên luôn hiện mờ. */
function Arrow({ className }: { className: string }) {
  return (
    <ArrowUpRight
      className={`h-4 w-4 shrink-0 -translate-x-1 translate-y-1 text-primary opacity-0 transition duration-200 group-hover:translate-x-0 group-hover:translate-y-0 group-hover:opacity-100 group-focus-visible:translate-x-0 group-focus-visible:translate-y-0 group-focus-visible:opacity-100 [@media(hover:none)]:translate-x-0 [@media(hover:none)]:translate-y-0 [@media(hover:none)]:opacity-50 ${className}`}
    />
  );
}
