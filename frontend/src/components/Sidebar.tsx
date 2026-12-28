import { useId, useState, type ReactNode } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { BookOpen, MessageSquare, Moon, PanelLeft, Plus, ScanLine, Settings, Sun, Trash2, type LucideIcon } from 'lucide-react';
import AppLogo from '@/components/AppLogo';
import { EASE_OUT } from '@/components/beui/ease';
import Pressable from '@/components/beui/Pressable';
import Pill from '@/components/beui/Pill';
import { IconButton } from '@/components/ui';
import { useApp } from '@/context/useApp';
import { morph, revealTheme } from '@/services/morph';
import type { Conversation, ViewKind } from '@/types';

const SIDE_ICON = 'text-side-muted hover:bg-side-hover hover:text-side-text';
const RECENT_DETECTIONS = 5;

const PAGES: { view: ViewKind; label: string; icon: LucideIcon }[] = [
  { view: 'detect', label: 'Nhận diện bệnh', icon: ScanLine },
  { view: 'knowledge', label: 'Tài liệu tra cứu', icon: BookOpen },
];

const rowClass = (active: boolean) =>
  `relative isolate flex items-center rounded-lg text-sm transition-colors ${
    active ? 'text-side-text' : 'text-side-text/85 hover:bg-side-hover hover:text-side-text'
  }`;

const ACTIVE_ROW = 'rounded-lg bg-side-active';

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <motion.section
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0, height: 0, paddingBottom: 0 }}
      transition={{ duration: 0.25, ease: EASE_OUT }}
      className="pb-6"
    >
      <h2 className="mb-1.5 px-2.5 font-sans text-xs font-medium tracking-normal text-side-muted">{title}</h2>
      <div className="space-y-0.5">{children}</div>
    </motion.section>
  );
}

/** Tách lịch sử thành hôm nay và trước đó, bỏ nhóm trống. */
function groupByDay(conversations: Conversation[]) {
  const startOfToday = new Date().setHours(0, 0, 0, 0);
  return [
    { title: 'Hôm nay', conversations: conversations.filter((c) => c.updatedAt >= startOfToday) },
    { title: 'Trước đó', conversations: conversations.filter((c) => c.updatedAt < startOfToday) },
  ].filter((group) => group.conversations.length > 0);
}

function ConversationRow({ conversation, pillGroup }: { conversation: Conversation; pillGroup: string }) {
  const { state, dispatch } = useApp();
  const [confirming, setConfirming] = useState(false);
  const active = state.view === 'chat' && state.activeConversationId === conversation.id;

  const open = () =>
    morph(() => {
      dispatch({ type: 'OPEN_CONVERSATION', payload: conversation.id });
      dispatch({ type: 'SET_VIEW', payload: 'chat' });
    });

  return (
    <motion.div
      initial={{ opacity: 0, height: 0, x: -12 }}
      animate={{ opacity: 1, height: 'auto', x: 0 }}
      exit={{ opacity: 0, height: 0, x: -12 }}
      transition={{ duration: 0.25, ease: EASE_OUT }}
      className={`group ${rowClass(active)}`}
      onMouseLeave={() => setConfirming(false)}
    >
      {active && <Pill group={pillGroup} className={ACTIVE_ROW} />}
      <button type="button" onClick={open} title={conversation.title} className="min-w-0 flex-1 truncate py-2 pl-2.5 text-left">
        {conversation.title}
      </button>
      {confirming ? (
        <button
          type="button"
          autoFocus
          onBlur={() => setConfirming(false)}
          onClick={() => dispatch({ type: 'DELETE_CONVERSATION', payload: conversation.id })}
          className="mr-1 rounded-md bg-danger-soft px-2 py-1 text-xs font-medium text-danger"
        >
          Xoá hẳn
        </button>
      ) : (
        <button
          type="button"
          onClick={() => setConfirming(true)}
          aria-label={`Xoá hội thoại ${conversation.title}`}
          title="Xoá hội thoại"
          className="p-2 text-side-muted transition-opacity hover:text-side-text focus-visible:opacity-100 md:opacity-0 md:group-hover:opacity-100"
        >
          <Trash2 className="h-3.5 w-3.5" />
        </button>
      )}
    </motion.div>
  );
}

/** `mobile`: bản mở dạng lớp phủ trên điện thoại, luôn hiện đủ chữ. */
export default function Sidebar({ mobile = false }: { mobile?: boolean }) {
  const { state, dispatch } = useApp();
  const pillGroup = useId();
  const collapsed = state.sidebarCollapsed && !mobile;
  const isDark = state.theme === 'dark';

  const openChat = () =>
    morph(() => {
      dispatch({ type: 'NEW_CHAT' });
      dispatch({ type: 'SET_VIEW', payload: 'chat' });
    });
  const openPage = (view: ViewKind) => morph(() => dispatch({ type: 'SET_VIEW', payload: view }));
  const themeLabel = isDark ? 'Chuyển sang giao diện sáng' : 'Chuyển sang giao diện tối';
  const history = groupByDay(state.conversations);
  const recentDetections = collapsed ? [] : state.detections.slice(0, RECENT_DETECTIONS);
  // Đang xem một lá có trong danh sách thì nền đánh dấu nằm ở lá đó, không nằm ở mục trang
  const openDetection = state.view === 'detect' ? recentDetections.find((d) => d.id === state.activeDetectionId) : undefined;

  return (
    <motion.aside
      layoutRoot
      className={`on-side flex h-full flex-col border border-[rgba(255,255,255,0.08)] bg-side text-side-text transition-[width] duration-200 [view-transition-name:sidebar] md:rounded-2xl ${collapsed ? 'w-16' : 'w-64'}`}
    >
      <div className={`flex items-center gap-2 px-3 py-4 ${collapsed ? 'flex-col' : 'justify-between'}`}>
        <AppLogo compact={collapsed} />
        <IconButton
          icon={PanelLeft}
          label={collapsed ? 'Mở rộng thanh bên' : 'Thu gọn thanh bên'}
          onClick={() => dispatch({ type: 'TOGGLE_SIDEBAR' })}
          className={`hidden md:inline-flex ${SIDE_ICON}`}
        />
      </div>

      <nav className="space-y-1 px-3">
        <Pressable
          onClick={openChat}
          aria-label="Cuộc trò chuyện mới"
          title={collapsed ? 'Cuộc trò chuyện mới' : undefined}
          className={`mb-2 flex w-full items-center gap-2.5 rounded-xl border border-[rgba(197,224,133,0.3)] bg-[rgba(197,224,133,0.14)] px-2.5 py-2.5 text-sm font-medium text-side-text transition-colors hover:bg-[rgba(197,224,133,0.22)] ${
            collapsed ? 'justify-center' : ''
          }`}
        >
          <Plus className="h-4 w-4 shrink-0 text-bud" />
          {!collapsed && 'Cuộc trò chuyện mới'}
        </Pressable>
        {PAGES.map(({ view, label, icon: Icon }) => (
          <button
            key={view}
            type="button"
            onClick={() => openPage(view)}
            aria-label={label}
            aria-current={state.view === view ? 'page' : undefined}
            title={collapsed ? label : undefined}
            className={`${rowClass(state.view === view)} w-full gap-2.5 px-2.5 py-2 ${collapsed ? 'justify-center' : ''}`}
          >
            {state.view === view && !openDetection && <Pill group={pillGroup} className={ACTIVE_ROW} />}
            <Icon className="h-4 w-4 shrink-0" />
            {!collapsed && label}
          </button>
        ))}
        {collapsed && (
          <button
            type="button"
            onClick={() => openPage('chat')}
            aria-label="Trò chuyện"
            title="Trò chuyện"
            className={`${rowClass(state.view === 'chat')} w-full justify-center py-2`}
          >
            {state.view === 'chat' && <Pill group={pillGroup} className={ACTIVE_ROW} />}
            <MessageSquare className="h-4 w-4" />
          </button>
        )}
      </nav>

      <motion.div layoutScroll className="mt-6 flex-1 overflow-y-auto px-3">
        {!collapsed && (
          <AnimatePresence initial={false}>
            {history.map(({ title, conversations }) => (
              <Section key={title} title={title}>
                <AnimatePresence initial={false}>
                  {conversations.map((c) => (
                    <ConversationRow key={c.id} conversation={c} pillGroup={pillGroup} />
                  ))}
                </AnimatePresence>
              </Section>
            ))}
          </AnimatePresence>
        )}
        {recentDetections.length > 0 && (
          <Section title="Lá đã kiểm tra">
            {recentDetections.map((d) => {
              const active = d === openDetection;
              return (
                <button
                  key={d.id}
                  type="button"
                  onClick={() =>
                    morph(() => {
                      dispatch({ type: 'OPEN_DETECTION', payload: d.id });
                      dispatch({ type: 'SET_VIEW', payload: 'detect' });
                    })
                  }
                  title={d.prediction.diseaseName}
                  className={`${rowClass(active)} w-full gap-2.5 px-2.5 py-1.5`}
                >
                  {active && <Pill group={pillGroup} className={ACTIVE_ROW} />}
                  <img src={d.imageUrl} alt="" className="h-7 w-7 shrink-0 rounded-md object-cover" />
                  <span className="truncate">{d.prediction.diseaseName}</span>
                </button>
              );
            })}
          </Section>
        )}
      </motion.div>

      <div className={`flex gap-1 border-t border-side-border p-3 ${collapsed ? 'flex-col items-center' : 'justify-between'}`}>
        <IconButton
          icon={isDark ? Sun : Moon}
          label={themeLabel}
          tooltip={collapsed ? 'right' : 'topLeft'}
          onClick={(e) => revealTheme(() => dispatch({ type: 'TOGGLE_THEME' }), e.currentTarget)}
          className={SIDE_ICON}
        />
        <IconButton
          icon={Settings}
          label="Cài đặt"
          tooltip={collapsed ? 'right' : 'topRight'}
          onClick={() => dispatch({ type: 'SET_SETTINGS_OPEN', payload: true })}
          className={SIDE_ICON}
        />
      </div>
    </motion.aside>
  );
}
