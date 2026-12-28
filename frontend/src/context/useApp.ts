import { createContext, useContext, type Dispatch } from 'react';
import type { Action, AppState, SendPayload } from './reducer';

export interface AppContextValue {
  state: AppState;
  dispatch: Dispatch<Action>;
  sendMessage: (payload: SendPayload) => void;
  retryLast: () => void;
  stopReply: () => void;
  runDetection: () => void;
  loadKnowledge: () => void;
}

export const AppContext = createContext<AppContextValue | null>(null);

export function useApp(): AppContextValue {
  const context = useContext(AppContext);
  if (!context) throw new Error('useApp phải nằm trong AppProvider');
  return context;
}
