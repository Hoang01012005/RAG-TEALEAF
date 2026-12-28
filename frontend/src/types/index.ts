export interface RagSource {
  id: string;
  documentTitle: string;
  documentType: string;
  excerpt: string;
  page?: number;
}

/** Loại câu trả lời backend trả về, quyết định nhãn hiển thị phía trên nội dung. */
export type AnswerType = 'answer' | 'excerpt' | 'clarify' | 'no_evidence' | 'smalltalk';

/** Kết quả ảnh hiện thành thẻ trong khung chat. */
export interface DetectionSummary {
  diseaseName: string;
  confidence: number;
  modelName: string;
  caution: string;
}

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  createdAt: number;
  sources?: RagSource[];
  imagePreview?: string;
  warnings?: string[];
  answerType?: AnswerType;
  suggestions?: string[];
  resolvedQuestion?: string;
  detection?: DetectionSummary;
}

/** Kết quả nhận diện ảnh được giữ trong suốt cuộc trò chuyện để trả lời các câu hỏi tiếp theo. */
export interface ImageDiagnosis {
  classId: number;
  diseaseName: string;
  status: VerificationStatus;
  confidence: number;
  alternatives: { classId: number; confidence: number }[];
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: Message[];
  diagnosis?: ImageDiagnosis;
}

export type CvModelId = 'ensemble' | 'densenet121' | 'resnet50' | 'vit_b16';

export interface PerModelVote {
  modelId: string;
  modelName: string;
  diseaseName: string;
  confidence: number;
}

export type VerificationStatus =
  | 'verified'
  | 'vlm_corrected'
  | 'not_tea_leaf'
  | 'uncertain'
  | 'cv_only'
  | 'low_confidence';

export interface DiseasePrediction {
  classId?: number;
  diseaseId: string;
  diseaseName: string;
  scientificName: string;
  confidence: number;
  isHealthy: boolean;
  modelDisplayName?: string;
  perModelVotes?: PerModelVote[];
  isTeaLeaf?: boolean;
  verificationStatus?: VerificationStatus;
  visualObservation?: string;
  verificationReason?: string;
  vlmModelUsed?: string;
  cvDiseaseName?: string;
  cvConfidence?: number;
  description: string;
  causes: string[];
  symptoms: string[];
  treatment: string[];
  prevention: string[];
  severity: 'low' | 'medium' | 'high';
  alternatives?: { classId?: number; diseaseName: string; confidence: number }[];
  inferenceTimeMs?: number;
}

export interface DetectionRecord {
  id: string;
  createdAt: number;
  imageUrl: string;
  imageName: string;
  prediction: DiseasePrediction;
}

export interface KnowledgeDocument {
  id: string;
  title: string;
  type: string;
  description: string;
  pages: number;
}

export interface KnowledgeCatalog {
  documents: KnowledgeDocument[];
  /** Số đoạn tài liệu của từng chủ đề, ví dụ { disease: 7 }. */
  topics: Record<string, number>;
}

export type ViewKind = 'chat' | 'detect' | 'knowledge';
