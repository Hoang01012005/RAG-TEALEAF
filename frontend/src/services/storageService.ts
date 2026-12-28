import type { Conversation, DetectionRecord } from '@/types';

const CONVERSATIONS_KEY = 'tea-leaf-ai:conversations';
const DETECTIONS_KEY = 'tea-leaf-ai:detections';

function read<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function write(key: string, value: unknown): boolean {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

/** Bộ nhớ trình duyệt đầy thì bỏ dần các mục cũ nhất, để ít nhất phần mới còn được lưu. */
function writeNewest<T>(key: string, items: T[]): void {
  let kept = items;
  while (!write(key, kept) && kept.length > 0) {
    kept = kept.slice(0, Math.floor(kept.length / 2));
  }
}

export function loadConversations(): Conversation[] {
  return read<Conversation[]>(CONVERSATIONS_KEY, []);
}

export function saveConversations(items: Conversation[]): void {
  writeNewest(CONVERSATIONS_KEY, items);
}

export function loadDetections(): DetectionRecord[] {
  return read<DetectionRecord[]>(DETECTIONS_KEY, []);
}

export function saveDetections(items: DetectionRecord[]): void {
  writeNewest(DETECTIONS_KEY, items);
}
