import { Menu, Plus } from 'lucide-react';
import AppLogo from '@/components/AppLogo';
import { IconButton } from '@/components/ui';
import { useApp } from '@/context/useApp';
import { morph } from '@/services/morph';

export default function MobileHeader() {
  const { dispatch } = useApp();
  const openChat = () =>
    morph(() => {
      dispatch({ type: 'NEW_CHAT' });
      dispatch({ type: 'SET_VIEW', payload: 'chat' });
    });
  return (
    <header className="flex items-center justify-between border-b border-border bg-card px-3 py-2 md:hidden">
      <IconButton icon={Menu} label="Mở thanh điều hướng" onClick={() => dispatch({ type: 'SET_SIDEBAR_OPEN', payload: true })} />
      <AppLogo />
      <IconButton icon={Plus} label="Cuộc trò chuyện mới" onClick={openChat} />
    </header>
  );
}
