import type {
  AnswerType,
  CvModelId,
  ImageDiagnosis,
  KnowledgeCatalog,
  RagSource,
} from '@/types';
import { mapPredictionResponse, type BackendPredictionResponse } from '@/services/predictionMapper';

const rawApiBase = import.meta.env.VITE_API_BASE_URL;
export const API_BASE_URL = (
  rawApiBase === 'same-origin'
    ? ''
    : rawApiBase !== undefined
    ? rawApiBase
    : import.meta.env.PROD
    ? ''
    : 'http://127.0.0.1:8000'
).replace(/\/+$/, '');

interface BackendErrorBody {
  detail?: string | { msg?: string }[];
}

interface BackendRagSource {
  chunk_id: string;
  document_title: string;
  document_type: string;
  section_title?: string;
  pages?: number[];
  excerpt: string;
}

interface BackendChatResponse {
  answer: string;
  sources: BackendRagSource[];
  deprecated_chemical_warnings?: string[];
  answer_type?: AnswerType;
  suggestions?: string[];
  resolved_question?: string | null;
}

interface BackendKnowledgeResponse {
  topics?: Record<string, number>;
  documents: {
    id: string;
    title: string;
    document_type: string;
    description: string;
    pages: number;
  }[];
}

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as BackendErrorBody;
    if (typeof data.detail === 'string' && data.detail.trim()) {
      return data.detail;
    }
    if (Array.isArray(data.detail) && data.detail.length > 0) {
      const msg = data.detail.map((item) => item.msg).filter(Boolean).join('; ');
      if (msg) return msg;
    }
  } catch {
    // Ignore JSON parse failures on non-JSON error responses
  }
  return `Máy chủ trả về lỗi HTTP ${res.status}.`;
}

function toUserFriendlyError(err: unknown, fallback: string): Error {
  if (err instanceof DOMException && err.name === 'AbortError') {
    return err;
  }
  if (err instanceof TypeError) {
    const target = API_BASE_URL || (typeof window !== 'undefined' ? window.location.origin : 'máy chủ');
    return new Error(
      `Không kết nối được máy chủ tại ${target}. Hãy kiểm tra backend FastAPI đang chạy.`
    );
  }
  if (err instanceof Error) {
    return err;
  }
  return new Error(fallback);
}

export async function predictImage(
  file: File,
  options?: { model?: CvModelId; signal?: AbortSignal }
) {
  const formData = new FormData();
  formData.append('file', file);

  const query = new URLSearchParams();
  if (options?.model) query.set('model', options.model);
  const qs = query.toString();

  try {
    const res = await fetch(`${API_BASE_URL}/predict${qs ? `?${qs}` : ''}`, {
      method: 'POST',
      body: formData,
      signal: options?.signal,
    });
    if (!res.ok) {
      throw new Error(await parseErrorMessage(res));
    }
    const data = (await res.json()) as BackendPredictionResponse;
    return {
      imageName: data.filename || file.name,
      prediction: mapPredictionResponse(data),
    };
  } catch (err) {
    throw toUserFriendlyError(err, 'Không phân tích được ảnh. Vui lòng thử lại.');
  }
}

export async function sendChatRequest(params: {
  question: string;
  history: { role: 'user' | 'assistant'; content: string }[];
  diagnosis?: ImageDiagnosis;
  /** Ảnh vừa gửi kèm chính câu hỏi này, nên được ưu tiên hơn bệnh đã nói tới trước đó. */
  imageJustUploaded?: boolean;
  signal?: AbortSignal;
}): Promise<{
  content: string;
  sources: RagSource[];
  warnings: string[];
  answerType?: AnswerType;
  suggestions: string[];
  resolvedQuestion?: string;
}> {
  const { diagnosis } = params;
  try {
    const res = await fetch(`${API_BASE_URL}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: params.question,
        history: params.history,
        class_id: diagnosis?.classId,
        diagnosis: diagnosis && {
          status: diagnosis.status,
          confidence: diagnosis.confidence,
          alternatives: diagnosis.alternatives.map((a) => ({
            class_id: a.classId,
            confidence: a.confidence,
          })),
          just_uploaded: params.imageJustUploaded ?? false,
        },
        top_k: 3,
        mode: 'hybrid',
        include_safety_chunks: true,
      }),
      signal: params.signal,
    });
    if (!res.ok) {
      throw new Error(await parseErrorMessage(res));
    }
    const data = (await res.json()) as BackendChatResponse;
    const sources: RagSource[] = (data.sources ?? []).map((s) => ({
      id: s.chunk_id,
      documentTitle: s.section_title ? `${s.document_title} — ${s.section_title}` : s.document_title,
      documentType: s.document_type,
      excerpt: s.excerpt,
      page: s.pages && s.pages.length > 0 ? s.pages[0] : undefined,
    }));
    return {
      content: data.answer,
      sources,
      warnings: data.deprecated_chemical_warnings ?? [],
      answerType: data.answer_type,
      suggestions: data.suggestions ?? [],
      resolvedQuestion: data.resolved_question ?? undefined,
    };
  } catch (err) {
    throw toUserFriendlyError(err, 'Không gửi được câu hỏi tới máy chủ. Vui lòng thử lại.');
  }
}

export async function fetchKnowledge(): Promise<KnowledgeCatalog> {
  try {
    const res = await fetch(`${API_BASE_URL}/knowledge`);
    if (!res.ok) throw new Error(await parseErrorMessage(res));
    const data = (await res.json()) as BackendKnowledgeResponse;
    return {
      topics: data.topics ?? {},
      documents: data.documents.map((doc) => ({
        id: doc.id,
        title: doc.title,
        type: doc.document_type,
        description: doc.description,
        pages: doc.pages,
      })),
    };
  } catch (err) {
    throw toUserFriendlyError(err, 'Không tải được danh mục tài liệu từ máy chủ.');
  }
}
