import type {
  Conversation,
  CvModelId,
  DetectionRecord,
  ImageDiagnosis,
  KnowledgeCatalog,
  ViewKind,
} from '@/types';
import { loadMotion, saveMotion } from '@/services/motion';
import { loadConversations, saveConversations, loadDetections, saveDetections } from '@/services/storageService';

export type SendPayload = {
  text: string;
  image?: string;
  file?: File;
  /** Kết quả nhận diện đã có sẵn, ví dụ khi bấm "Hỏi trợ lý về kết quả này". */
  diagnosis?: ImageDiagnosis;
  /** Mở hội thoại mới thay vì nối vào hội thoại đang xem. */
  newConversation?: boolean;
};

interface PendingRequest {
  conversationId: string;
  payload: SendPayload;
}

export type Action =
  | { type: 'SET_VIEW'; payload: ViewKind }
  | { type: 'TOGGLE_SIDEBAR' }
  | { type: 'SET_SIDEBAR_OPEN'; payload: boolean }
  | { type: 'TOGGLE_THEME' }
  | { type: 'TOGGLE_MOTION' }
  | { type: 'NEW_CHAT' }
  | { type: 'OPEN_CONVERSATION'; payload: string }
  | { type: 'DELETE_CONVERSATION'; payload: string }
  | { type: 'APPEND_MESSAGE'; payload: { conversationId: string; message: Conversation['messages'][number]; title?: string } }
  | { type: 'APPEND_ASSISTANT_MESSAGE'; payload: { conversationId: string; message: Conversation['messages'][number] } }
  | { type: 'SET_DIAGNOSIS'; payload: { conversationId: string; diagnosis: ImageDiagnosis | undefined } }
  | { type: 'START_REQUEST'; payload: PendingRequest }
  | { type: 'FINISH_REQUEST' }
  | { type: 'FAIL_REQUEST'; payload: string }
  | { type: 'SET_UPLOADED_IMAGE'; payload: { url: string; name: string; file: File } | null }
  | { type: 'SET_SELECTED_MODEL'; payload: CvModelId }
  | { type: 'START_DETECTION' }
  | { type: 'SET_DETECT_ERROR'; payload: string | null }
  | { type: 'FINISH_DETECTION'; payload: DetectionRecord }
  | { type: 'OPEN_DETECTION'; payload: string }
  | { type: 'CLEAR_ACTIVE_DETECTION' }
  | { type: 'SET_KNOWLEDGE'; payload: KnowledgeCatalog }
  | { type: 'SET_KNOWLEDGE_ERROR'; payload: string | null }
  | { type: 'SET_SETTINGS_OPEN'; payload: boolean }
  | { type: 'CLEAR_ALL_DATA' };

export interface AppState {
  view: ViewKind;
  theme: 'light' | 'dark';
  /** Có chạy hiệu ứng chuyển động hay không. */
  motion: boolean;
  sidebarCollapsed: boolean;
  sidebarOpenMobile: boolean;
  conversations: Conversation[];
  activeConversationId: string | null;
  sending: boolean;
  chatError: string | null;
  /** Câu vừa gửi mà chưa có câu trả lời, giữ lại để hiện trạng thái chờ và để thử lại. */
  lastMessage: PendingRequest | null;
  uploadedImage: { url: string; name: string; file: File } | null;
  selectedModel: CvModelId;
  detecting: boolean;
  detectError: string | null;
  detections: DetectionRecord[];
  activeDetectionId: string | null;
  knowledge: KnowledgeCatalog | null;
  knowledgeError: string | null;
  settingsOpen: boolean;
}

export function uid(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

export function titleFrom(text: string): string {
  const t = text.trim().replace(/\s+/g, ' ');
  return t.length > 42 ? `${t.slice(0, 42)}…` : t || 'Hội thoại mới';
}

export function initialState(): AppState {
  let theme: 'light' | 'dark' = 'light';
  try {
    const raw = localStorage.getItem('tea-leaf-ai:theme');
    theme = raw === 'dark' ? 'dark' : 'light';
  } catch {
    theme = 'light';
  }
  return {
    view: 'chat',
    theme,
    motion: loadMotion(),
    sidebarCollapsed: false,
    sidebarOpenMobile: false,
    conversations: loadConversations(),
    activeConversationId: null,
    sending: false,
    chatError: null,
    lastMessage: null,
    uploadedImage: null,
    selectedModel: 'ensemble',
    detecting: false,
    detectError: null,
    detections: loadDetections(),
    activeDetectionId: null,
    knowledge: null,
    knowledgeError: null,
    settingsOpen: false,
  };
}

const MAX_SAVED_CONVERSATIONS = 30;

function persistConversations(conversations: Conversation[]): void {
  // Ảnh base64 có thể làm quá tải localStorage: bỏ ảnh khỏi tin nhắn cũ khi lưu.
  const trimmed = conversations.slice(0, MAX_SAVED_CONVERSATIONS).map((c) => ({
    ...c,
    messages: c.messages.map((m) =>
      m.imagePreview && m.imagePreview.length > 200_000 ? { ...m, imagePreview: undefined } : m
    ),
  }));
  saveConversations(trimmed);
}

export function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case 'SET_VIEW':
      return { ...state, view: action.payload, sidebarOpenMobile: false };
    case 'TOGGLE_SIDEBAR':
      return { ...state, sidebarCollapsed: !state.sidebarCollapsed };
    case 'SET_SIDEBAR_OPEN':
      return { ...state, sidebarOpenMobile: action.payload };
    case 'TOGGLE_THEME': {
      const theme = state.theme === 'dark' ? 'light' : 'dark';
      try {
        localStorage.setItem('tea-leaf-ai:theme', theme);
      } catch {
        // Bỏ qua lỗi lưu trữ nếu localStorage bị chặn.
      }
      return { ...state, theme };
    }
    case 'TOGGLE_MOTION': {
      const motion = !state.motion;
      saveMotion(motion);
      return { ...state, motion };
    }
    case 'NEW_CHAT':
      return { ...state, activeConversationId: null, sidebarOpenMobile: false };
    case 'OPEN_CONVERSATION':
      return { ...state, activeConversationId: action.payload, sidebarOpenMobile: false };
    case 'DELETE_CONVERSATION': {
      const next = state.conversations.filter((c) => c.id !== action.payload);
      const wasWaiting = state.lastMessage?.conversationId === action.payload;
      persistConversations(next);
      return {
        ...state,
        sending: wasWaiting ? false : state.sending,
        chatError: wasWaiting ? null : state.chatError,
        lastMessage: wasWaiting ? null : state.lastMessage,
        conversations: next,
        activeConversationId:
          state.activeConversationId === action.payload ? null : state.activeConversationId,
      };
    }
    case 'APPEND_MESSAGE': {
      const { conversationId, message, title } = action.payload;
      const exists = state.conversations.some((c) => c.id === conversationId);
      let conversations: Conversation[];
      if (!exists) {
        conversations = [
          {
            id: conversationId,
            title: title ?? titleFrom(message.content),
            createdAt: Date.now(),
            updatedAt: Date.now(),
            messages: [message],
          },
          ...state.conversations,
        ];
      } else {
        conversations = state.conversations.map((c) =>
          c.id === conversationId
            ? {
                ...c,
                title: title && c.messages.length === 0 ? title : c.title,
                messages: [...c.messages, message],
                updatedAt: Date.now(),
              }
            : c
        );
      }
      conversations.sort((a, b) => b.updatedAt - a.updatedAt);
      persistConversations(conversations);
      return { ...state, conversations, activeConversationId: conversationId };
    }
    case 'APPEND_ASSISTANT_MESSAGE': {
      const { conversationId, message } = action.payload;
      // Nếu hội thoại đã bị xoá trong lúc chờ phản hồi thì bỏ qua thay vì tự tạo lại
      const exists = state.conversations.some((c) => c.id === conversationId);
      if (!exists) {
        return state;
      }
      const conversations = state.conversations
        .map((c) =>
          c.id === conversationId
            ? { ...c, messages: [...c.messages, message], updatedAt: Date.now() }
            : c
        )
        .sort((a, b) => b.updatedAt - a.updatedAt);
      persistConversations(conversations);
      // Không ép chuyển activeConversationId nếu người dùng đã sang hội thoại khác
      return { ...state, conversations };
    }
    case 'SET_DIAGNOSIS': {
      const { conversationId, diagnosis } = action.payload;
      const conversations = state.conversations.map((c) =>
        c.id === conversationId ? { ...c, diagnosis } : c
      );
      persistConversations(conversations);
      return { ...state, conversations };
    }
    case 'START_REQUEST':
      return { ...state, sending: true, chatError: null, lastMessage: action.payload };
    case 'FINISH_REQUEST':
      return { ...state, sending: false, chatError: null, lastMessage: null };
    case 'FAIL_REQUEST':
      return { ...state, sending: false, chatError: action.payload };
    case 'SET_UPLOADED_IMAGE':
      return { ...state, uploadedImage: action.payload, detectError: null };
    case 'SET_SELECTED_MODEL':
      return { ...state, selectedModel: action.payload, detectError: null };
    case 'START_DETECTION':
      return { ...state, detecting: true, detectError: null };
    case 'SET_DETECT_ERROR':
      return { ...state, detectError: action.payload, detecting: false };
    case 'FINISH_DETECTION': {
      const detections = [action.payload, ...state.detections].slice(0, 20);
      saveDetections(detections);
      return { ...state, detections, detecting: false, activeDetectionId: action.payload.id, uploadedImage: null };
    }
    case 'OPEN_DETECTION':
      return { ...state, activeDetectionId: action.payload, detectError: null, sidebarOpenMobile: false };
    case 'CLEAR_ACTIVE_DETECTION':
      return { ...state, activeDetectionId: null };
    case 'SET_KNOWLEDGE':
      return { ...state, knowledge: action.payload, knowledgeError: null };
    case 'SET_KNOWLEDGE_ERROR':
      return { ...state, knowledgeError: action.payload };
    case 'SET_SETTINGS_OPEN':
      return {
        ...state,
        settingsOpen: action.payload,
        sidebarOpenMobile: action.payload ? false : state.sidebarOpenMobile,
      };
    case 'CLEAR_ALL_DATA':
      saveConversations([]);
      saveDetections([]);
      return {
        ...state,
        conversations: [],
        detections: [],
        activeConversationId: null,
        activeDetectionId: null,
        sending: false,
        lastMessage: null,
        chatError: null,
      };
    default:
      return state;
  }
}
