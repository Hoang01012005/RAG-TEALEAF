import { useEffect, useRef } from 'react';
import { BookOpen, ChevronDown } from 'lucide-react';
import Disclosure from '@/components/beui/Disclosure';
import { isStill } from '@/services/motion';
import type { RagSource } from '@/types';

interface Props {
  sources: RagSource[];
  open: boolean;
  onToggle: (open: boolean) => void;
  /** Số nguồn vừa được bấm trong câu trả lời, tính từ 1. */
  focused: number | null;
}

export default function SourceReferences({ sources, open, onToggle, focused }: Props) {
  const focusedRef = useRef<HTMLLIElement>(null);

  useEffect(() => {
    if (open && focused !== null) focusedRef.current?.scrollIntoView({ behavior: isStill() ? 'auto' : 'smooth', block: 'nearest' });
  }, [open, focused]);

  return (
    <div className="mt-3">
      <button
        type="button"
        onClick={() => onToggle(!open)}
        aria-expanded={open}
        className="inline-flex items-center gap-2 rounded-lg py-1 text-[13px] font-medium text-muted transition-colors hover:text-text"
      >
        <BookOpen className="h-4 w-4 text-primary" />
        {sources.length} nguồn trong tài liệu
        <ChevronDown className={`h-4 w-4 transition-transform duration-300 ${open ? 'rotate-180' : ''}`} />
      </button>
      <Disclosure open={open}>
        <ol className="mt-2 divide-y divide-border rounded-xl border border-border bg-card">
          {sources.map((source, i) => {
            const isFocused = focused === i + 1;
            return (
              <li
                key={source.id}
                ref={isFocused ? focusedRef : undefined}
                className={`px-4 py-3 transition-colors duration-300 first:rounded-t-xl last:rounded-b-xl ${isFocused ? 'bg-primary-soft' : ''}`}
              >
                <p className="text-[13px] font-semibold leading-snug text-text">
                  <span className="tabular-nums text-primary">[{i + 1}]</span> {source.documentTitle}
                  {source.page !== undefined && <span className="font-normal text-muted">, trang {source.page}</span>}
                </p>
                <p className="mt-1 text-[13px] leading-relaxed text-text/85">{source.excerpt}</p>
              </li>
            );
          })}
        </ol>
      </Disclosure>
    </div>
  );
}
