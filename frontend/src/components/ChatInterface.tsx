import { useEffect, useRef, useState } from 'react';
import { AlertCircle } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { TeaBudMark } from '@/components/AppLogo';
import { EASE_OUT, SPRING_LAYOUT } from '@/components/beui/ease';
import ChatInput from '@/components/ChatInput';
import MessageBubble from '@/components/MessageBubble';
import { Notice } from '@/components/ui';
import { WelcomeHeading, WelcomeQuestions } from '@/components/WelcomeScreen';
import { useApp } from '@/context/useApp';
import { isStill } from '@/services/motion';

const SLOW_AFTER_SECONDS = 15;

/** Tin nhắn mới: câu hỏi bật lên từ phía ô nhập, câu trả lời hiện rõ dần. */
const MESSAGE_ENTER = {
  user: { opacity: 0, y: 24, scale: 0.94 },
  assistant: { opacity: 0, y: 10, filter: 'blur(5px)' },
};

function WaitingForAnswer() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => window.clearInterval(timer);
  }, []);
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: EASE_OUT, delay: 0.15 }}
      className="flex items-center gap-3"
      role="status"
    >
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-side text-bud">
        <TeaBudMark growing />
      </div>
      <p className="text-sm text-muted">
        <span className="text-shimmer font-medium">
          {seconds < SLOW_AFTER_SECONDS ? 'Đang tra tài liệu' : 'Câu này cần nhiều thời gian hơn, bạn không cần gửi lại'}
        </span>
        <span aria-hidden="true" className="tabular-nums"> ({seconds} giây)</span>
      </p>
    </motion.div>
  );
}

/** Triền đồi nhạt ở chân khung chat, nối với cảnh ở màn hình chào. */
function DistantHills() {
  return (
    <svg
      viewBox="0 0 1200 200"
      preserveAspectRatio="none"
      className="pointer-events-none absolute inset-x-0 bottom-0 h-44 w-full"
      aria-hidden="true"
    >
      <path className="fill-hill-sky" opacity="0.5" d="M0 120 C 180 40, 330 60, 520 110 S 880 10, 1200 70 V200 H0Z" />
      <path className="fill-hill-sky" d="M0 170 C 220 100, 420 120, 640 160 S 1010 90, 1200 130 V200 H0Z" />
    </svg>
  );
}

export default function ChatInterface() {
  const { state, retryLast, sendMessage } = useApp();
  const bottomRef = useRef<HTMLDivElement>(null);
  const conversation = state.conversations.find((c) => c.id === state.activeConversationId);
  const messages = conversation?.messages ?? [];
  // Đang chờ hoặc lỗi ở hội thoại khác thì không hiện ở hội thoại này
  const isAboutThisChat = conversation !== undefined && state.lastMessage?.conversationId === conversation.id;

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: isStill() ? 'auto' : 'smooth' });
  }, [conversation?.id, messages.length, state.sending]);

  const isWelcome = messages.length === 0;

  // Ô nhập luôn ở cùng một chỗ trong cây để chữ đang gõ dở không mất khi đổi màn hình
  return (
    <div className={`relative flex min-h-0 flex-1 flex-col ${isWelcome ? 'overflow-y-auto' : ''}`}>
      {!isWelcome && <DistantHills />}
      {isWelcome ? (
        <WelcomeHeading />
      ) : (
        <div className="relative flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl space-y-7 px-4 py-7 sm:px-6">
            {/* Mở lại hội thoại cũ thì hiện ngay, chỉ tin nhắn mới tới mới có hiệu ứng */}
            <AnimatePresence key={conversation?.id} initial={false}>
              {messages.map((message, i) => (
                <motion.div
                  key={message.id}
                  initial={MESSAGE_ENTER[message.role]}
                  animate={{ opacity: 1, y: 0, scale: 1, filter: 'blur(0px)' }}
                  transition={message.role === 'user' ? SPRING_LAYOUT : { duration: 0.45, ease: EASE_OUT }}
                  className="origin-bottom-right"
                >
                  <MessageBubble
                    message={message}
                    onAsk={i === messages.length - 1 && !state.sending ? (question) => sendMessage({ text: question }) : undefined}
                  />
                </motion.div>
              ))}
            </AnimatePresence>
            {isAboutThisChat && state.sending && <WaitingForAnswer />}
            {isAboutThisChat && state.chatError && (
              <Notice
                tone="danger"
                icon={AlertCircle}
                action={
                  <button type="button" onClick={retryLast} className="shrink-0 font-semibold underline hover:no-underline">
                    Thử lại
                  </button>
                }
              >
                {state.chatError}
              </Notice>
            )}
            <div ref={bottomRef} />
          </div>
        </div>
      )}
      <ChatInput large={isWelcome} />
      {isWelcome && <WelcomeQuestions />}
    </div>
  );
}
