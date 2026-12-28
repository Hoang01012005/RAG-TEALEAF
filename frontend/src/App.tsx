import { useEffect } from 'react';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import { useApp } from '@/context/useApp';
import Sidebar from '@/components/Sidebar';
import ChatInterface from '@/components/ChatInterface';
import DetectionPanel from '@/components/DetectionPanel';
import KnowledgeBase from '@/components/KnowledgeBase';
import SettingsModal from '@/components/SettingsModal';
import MobileHeader from '@/components/MobileHeader';
import TeaScene from '@/components/TeaScene';
import { EASE_OUT, SPRING_PANEL } from '@/components/beui/ease';
import { IconButton } from '@/components/ui';
import { X } from 'lucide-react';

export default function App() {
  const { state, dispatch, loadKnowledge } = useApp();

  useEffect(() => {
    if (state.view === 'knowledge') {
      loadKnowledge();
    }
  }, [state.view, loadKnowledge]);

  const conversation = state.conversations.find((c) => c.id === state.activeConversationId);
  const isWelcome = state.view === 'chat' && !conversation?.messages.length;
  const closeMobileSidebar = () => dispatch({ type: 'SET_SIDEBAR_OPEN', payload: false });

  // Theo nút "Hiệu ứng chuyển động" trong Cài đặt, không theo thẳng cài đặt của máy
  return (
    <MotionConfig reducedMotion={state.motion ? 'never' : 'always'}>
      <div className="flex h-screen bg-background text-text supports-[height:100dvh]:h-dvh">
        {isWelcome && <TeaScene dark={state.theme === 'dark'} still={!state.motion} />}
        <div className="relative z-10 hidden h-full shrink-0 py-3 pl-3 md:block">
          <Sidebar />
        </div>

        <AnimatePresence>
          {state.sidebarOpenMobile && (
            <div key="mobile-sidebar" className="fixed inset-0 z-40 flex md:hidden">
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.2, ease: EASE_OUT }}
                className="absolute inset-0 bg-black/50"
                onClick={closeMobileSidebar}
              />
              <motion.div
                initial={{ x: '-120%' }}
                animate={{ x: 0 }}
                exit={{ x: '-120%', transition: { duration: 0.22, ease: EASE_OUT } }}
                transition={SPRING_PANEL}
                className="relative h-full"
              >
                <Sidebar mobile />
                <IconButton
                  icon={X}
                  label="Đóng thanh bên"
                  onClick={closeMobileSidebar}
                  className="!absolute -right-12 top-4 bg-card text-text"
                />
              </motion.div>
            </div>
          )}
        </AnimatePresence>

        <main className="relative flex min-w-0 flex-1 flex-col">
          <MobileHeader />
          {state.view === 'chat' && <ChatInterface />}
          {state.view === 'detect' && <DetectionPanel />}
          {state.view === 'knowledge' && <KnowledgeBase />}
        </main>

        <SettingsModal />
      </div>
    </MotionConfig>
  );
}
