import type { ReactNode } from 'react';
import { ShieldAlert } from 'lucide-react';
import { Notice } from '@/components/ui';

type Block =
  | { kind: 'paragraph'; text: string }
  | { kind: 'list'; items: string[] }
  | { kind: 'note'; lines: string[] }
  | { kind: 'space' };

const BULLET = /^\s*[-•]\s+/;
const QUOTE = /^>\s?/;

interface Props {
  content: string;
  /** Bấm vào số nguồn [1] trong câu trả lời. */
  onCite?: (index: number) => void;
}

/** Gom các dòng liền nhau thành đoạn văn, danh sách hoặc khối lưu ý. */
function parseBlocks(content: string): Block[] {
  const blocks: Block[] = [];
  for (const line of content.split('\n')) {
    const last = blocks[blocks.length - 1];
    if (BULLET.test(line)) {
      const item = line.replace(BULLET, '');
      if (last?.kind === 'list') last.items.push(item);
      else blocks.push({ kind: 'list', items: [item] });
    } else if (QUOTE.test(line)) {
      const text = line.replace(QUOTE, '');
      if (last?.kind === 'note') last.lines.push(text);
      else blocks.push({ kind: 'note', lines: [text] });
    } else if (line.trim() === '') {
      if (last && last.kind !== 'space') blocks.push({ kind: 'space' });
    } else {
      blocks.push({ kind: 'paragraph', text: line });
    }
  }
  return blocks;
}

/** Chữ in đậm và số nguồn bấm được. */
function renderInline(text: string, onCite?: (index: number) => void): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|\[\d{1,2}\])/g).map((part, i) => {
    const bold = part.match(/^\*\*(.+)\*\*$/);
    if (bold) {
      return (
        <strong key={i} className="font-semibold">
          {bold[1]}
        </strong>
      );
    }
    const cite = part.match(/^\[(\d{1,2})\]$/);
    if (cite && onCite) {
      return (
        <button
          key={i}
          type="button"
          onClick={() => onCite(Number(cite[1]))}
          title="Xem nguồn"
          aria-label={`Xem nguồn ${cite[1]}`}
          className="mx-0.5 rounded bg-primary-soft px-1.5 align-[1px] text-xs font-semibold tabular-nums leading-5 text-primary transition-colors hover:bg-primary hover:text-on-primary"
        >
          {cite[1]}
        </button>
      );
    }
    return part;
  });
}

export default function MessageContent({ content, onCite }: Props) {
  return parseBlocks(content).map((block, i) => {
    switch (block.kind) {
      case 'space':
        return <div key={i} className="h-2" />;
      case 'list':
        return (
          <ul key={i} className="list-disc space-y-1 pl-5 marker:text-primary">
            {block.items.map((item, j) => (
              <li key={j} className="leading-7">
                {renderInline(item, onCite)}
              </li>
            ))}
          </ul>
        );
      case 'note':
        return (
          <Notice key={i} icon={ShieldAlert}>
            {block.lines.map((line, j) => (
              <p key={j}>{renderInline(line, onCite)}</p>
            ))}
          </Notice>
        );
      default:
        return (
          <p key={i} className="leading-7">
            {renderInline(block.text, onCite)}
          </p>
        );
    }
  });
}
