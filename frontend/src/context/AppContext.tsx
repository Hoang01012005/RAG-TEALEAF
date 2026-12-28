import { useCallback, useEffect, useLayoutEffect, useReducer, useRef, type Dispatch, type ReactNode } from 'react';
import { DEFAULT_IMAGE_QUESTION } from '@/data/questions';
import { fetchKnowledge, predictImage, sendChatRequest } from '@/services/apiService';
import { morph } from '@/services/morph';
import { applyMotion } from '@/services/motion';
import { toImageDiagnosis } from '@/services/predictionMapper';
import type { DiseasePrediction, ImageDiagnosis, Message } from '@/types';
import { initialState, reducer, titleFrom, uid, type Action, type SendPayload } from './reducer';
import { AppContext } from './useApp';

/** Số tin gửi kèm câu hỏi. Máy chủ chỉ dùng vài tin cuối để hiểu câu nối tiếp, phần còn lại để nhớ tên người dùng. */
/** Máy chủ đọc lại cả cuộc trò chuyện để nhớ điều người dùng đã kể, nên gửi gần như toàn bộ. */
const HISTORY_LIMIT = 200;

type NewReply = Omit<Message, 'id' | 'role' | 'createdAt'>;

const errorMessage = (err: unknown, fallback: string) => (err instanceof Error && err.message ? err.message : fallback);
const isAbort = (err: unknown) => err instanceof DOMException && err.name === 'AbortError';

/** Lịch sử gửi cho máy chủ. `messages` không gồm câu đang hỏi. */
const toHistory = (messages: Message[]) =>
  messages
    .filter((m) => m.content.trim().length > 0)
    .slice(-HISTORY_LIMIT)
    .map((m) => ({ role: m.role, content: m.content }));

/** Ảnh không phải lá chè: báo rõ và dừng, không tư vấn bệnh dựa trên ảnh này. */
function rejectedImageReply(prediction: DiseasePrediction, question: string): NewReply {
  const askedSomething = question.trim() !== '' && question !== DEFAULT_IMAGE_QUESTION;
  const hint = askedSomething ? '\n\nNếu câu hỏi không liên quan tới ảnh, hãy gửi lại câu hỏi mà không kèm ảnh.' : '';
  return { content: `**${prediction.diseaseName}**\n\n${prediction.description}${hint}` };
}

function detectionReply(prediction: DiseasePrediction): NewReply {
  const modelName = prediction.modelDisplayName ?? 'mô hình ảnh';
  const caution =
    prediction.verificationStatus === 'low_confidence'
      ? prediction.verificationReason ?? 'Độ tin cậy thấp. Bạn nên chụp lại ảnh rõ hơn.'
      : 'Kết quả từ ảnh chỉ để tham khảo, nên đối chiếu với dấu hiệu trên cây.';
  const { diseaseName, confidence } = prediction;
  return {
    // Máy chủ đọc lại câu này trong lịch sử, giao diện thì hiện thẻ `detection`
    content: `**Dự đoán từ ${modelName}: ${diseaseName} (${Math.round(confidence * 100)}%)**\n\n${caution}`,
    detection: { diseaseName, confidence, modelName, caution },
  };
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [state, dispatchRaw] = useReducer(reducer, undefined, initialState);
  const conversationsRef = useRef(state.conversations);
  conversationsRef.current = state.conversations;
  const knowledgeRequestedRef = useRef(false);
  /** Đã bấm gửi nhưng màn hình chưa kịp đổi: chặn bấm hai lần liền. */
  const startingRef = useRef(false);
  /** Câu hỏi đang chờ máy chủ trả lời. */
  const pendingRef = useRef<{ conversationId: string; controller: AbortController } | null>(null);

  // Đổi màu ngay trong lần vẽ này để hiệu ứng loang màu chụp đúng giao diện mới
  useLayoutEffect(() => {
    document.documentElement.classList.toggle('dark', state.theme === 'dark');
  }, [state.theme]);

  // Đặt trước khi vẽ để không hiện thoáng hiệu ứng mà người dùng đã tắt
  useLayoutEffect(() => {
    applyMotion(state.motion);
  }, [state.motion]);

  useEffect(() => () => pendingRef.current?.controller.abort(), []);

  const dispatch: Dispatch<Action> = useCallback((action) => {
    const pending = pendingRef.current;
    const removesPending =
      action.type === 'CLEAR_ALL_DATA' ||
      (action.type === 'DELETE_CONVERSATION' && action.payload === pending?.conversationId);
    if (removesPending) pending?.controller.abort();
    dispatchRaw(action);
  }, []);

  const messagesOf = (conversationId: string) =>
    conversationsRef.current.find((c) => c.id === conversationId)?.messages ?? [];

  const requestReply = async (conversationId: string, payload: SendPayload, priorMessages: Message[]) => {
    pendingRef.current?.controller.abort();
    const controller = new AbortController();
    const { signal } = controller;
    pendingRef.current = { conversationId, controller };

    const reply = (message: NewReply) =>
      dispatch({
        type: 'APPEND_ASSISTANT_MESSAGE',
        payload: { conversationId, message: { ...message, id: uid(), role: 'assistant', createdAt: Date.now() } },
      });
    const remember = (diagnosis: ImageDiagnosis | undefined) =>
      dispatch({ type: 'SET_DIAGNOSIS', payload: { conversationId, diagnosis } });

    dispatch({ type: 'START_REQUEST', payload: { conversationId, payload } });
    try {
      let diagnosis = payload.diagnosis ?? conversationsRef.current.find((c) => c.id === conversationId)?.diagnosis;

      if (payload.file && !payload.diagnosis) {
        const { prediction } = await predictImage(payload.file, { model: state.selectedModel, signal });
        if (prediction.isTeaLeaf === false) {
          remember(undefined);
          reply(rejectedImageReply(prediction, payload.text));
          dispatch({ type: 'FINISH_REQUEST' });
          return;
        }
        diagnosis = toImageDiagnosis(prediction);
        if (diagnosis) {
          remember(diagnosis);
          // Nếu bước hỏi đáp lỗi, lần gửi lại dùng luôn kết quả này thay vì nhận diện lại
          dispatch({ type: 'START_REQUEST', payload: { conversationId, payload: { ...payload, diagnosis } } });
        }
        reply(detectionReply(prediction));
      }

      reply(
        await sendChatRequest({
          question: payload.text,
          history: toHistory(priorMessages),
          diagnosis,
          imageJustUploaded: payload.file !== undefined || payload.diagnosis !== undefined,
          signal,
        })
      );
      dispatch({ type: 'FINISH_REQUEST' });
    } catch (err) {
      if (isAbort(err)) return;
      dispatch({ type: 'FAIL_REQUEST', payload: errorMessage(err, 'Không gửi được câu hỏi. Vui lòng thử lại.') });
    }
  };

  const sendMessage = (payload: SendPayload) => {
    if (state.sending || startingRef.current) return;
    const conversationId = (payload.newConversation ? null : state.activeConversationId) ?? uid();
    if (messagesOf(conversationId).length > 0) {
      startConversationTurn(conversationId, payload);
      return;
    }
    startingRef.current = true;
    morph(() => {
      startingRef.current = false;
      startConversationTurn(conversationId, payload);
    });
  };

  const startConversationTurn = (conversationId: string, payload: SendPayload) => {
    const priorMessages = messagesOf(conversationId);
    dispatch({
      type: 'APPEND_MESSAGE',
      payload: {
        conversationId,
        message: { id: uid(), role: 'user', content: payload.text, createdAt: Date.now(), imagePreview: payload.image },
        title: titleFrom(payload.text),
      },
    });
    dispatch({ type: 'SET_VIEW', payload: 'chat' });
    if (payload.diagnosis) {
      dispatch({ type: 'SET_DIAGNOSIS', payload: { conversationId, diagnosis: payload.diagnosis } });
    }
    void requestReply(conversationId, payload, priorMessages);
  };

  const retryLast = () => {
    if (state.sending || !state.lastMessage) return;
    const { conversationId, payload } = state.lastMessage;
    // Bỏ câu hỏi vừa thất bại khỏi lịch sử vì nó được gửi lại làm câu hỏi hiện tại
    const messages = messagesOf(conversationId);
    const lastQuestion = messages.map((m) => m.role).lastIndexOf('user');
    void requestReply(conversationId, payload, messages.slice(0, Math.max(lastQuestion, 0)));
  };

  const stopReply = () => {
    pendingRef.current?.controller.abort();
    dispatch({ type: 'FAIL_REQUEST', payload: 'Đã dừng câu trả lời.' });
  };

  const runDetection = async () => {
    const uploaded = state.uploadedImage;
    if (!uploaded || state.detecting) return;
    dispatch({ type: 'START_DETECTION' });
    try {
      const { imageName, prediction } = await predictImage(uploaded.file, { model: state.selectedModel });
      morph(() =>
        dispatch({
          type: 'FINISH_DETECTION',
          payload: { id: uid(), createdAt: Date.now(), imageUrl: uploaded.url, imageName, prediction },
        })
      );
    } catch (err) {
      dispatch({ type: 'SET_DETECT_ERROR', payload: errorMessage(err, 'Không phân tích được ảnh. Vui lòng thử lại.') });
    }
  };

  const loadKnowledge = useCallback(() => {
    if (knowledgeRequestedRef.current) return;
    knowledgeRequestedRef.current = true;
    dispatch({ type: 'SET_KNOWLEDGE_ERROR', payload: null });
    fetchKnowledge()
      .then((catalog) => dispatch({ type: 'SET_KNOWLEDGE', payload: catalog }))
      .catch((err) => {
        knowledgeRequestedRef.current = false;
        dispatch({ type: 'SET_KNOWLEDGE_ERROR', payload: errorMessage(err, 'Không tải được danh mục tài liệu.') });
      });
  }, [dispatch]);

  return (
    <AppContext.Provider
      value={{
        state,
        dispatch,
        sendMessage,
        retryLast,
        stopReply,
        runDetection: () => void runDetection(),
        loadKnowledge,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}
