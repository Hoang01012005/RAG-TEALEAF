import { DISEASES } from '@/data/diseases';
import type { DiseasePrediction, ImageDiagnosis, VerificationStatus } from '@/types';

interface BackendClassProbability {
  class_id: number;
  disease: string;
  disease_vi: string;
  confidence: number;
}

interface BackendPerModelPrediction {
  model_id: string;
  model_name: string;
  class_id: number;
  disease: string;
  disease_vi: string;
  confidence: number;
}

export interface BackendPredictionResponse {
  success: boolean;
  filename: string;
  class_id: number;
  disease: string;
  disease_vi: string;
  confidence: number;
  all_probabilities: BackendClassProbability[];
  inference_time_ms: number;
  device_used: string;
  model_used?: string;
  model_display_name?: string;
  per_model_predictions?: BackendPerModelPrediction[];
  is_tea_leaf?: boolean | null;
  verification_status?: VerificationStatus;
  visual_observation?: string | null;
  verification_reason?: string | null;
  vlm_model_used?: string | null;
  cv_class_id?: number | null;
  cv_disease_vi?: string | null;
  cv_confidence?: number | null;
  confidence_margin?: number | null;
}

/** Đổi phản hồi của /predict sang dạng giao diện dùng, ghép thêm phần mô tả bệnh. */
export function mapPredictionResponse(res: BackendPredictionResponse): DiseasePrediction {
  const isTeaLeaf = res.is_tea_leaf ?? undefined;
  const measured = {
    classId: res.class_id,
    confidence: res.confidence ?? 0,
    modelDisplayName: res.model_display_name,
    isTeaLeaf,
    verificationStatus: res.verification_status ?? ('cv_only' as const),
    visualObservation: res.visual_observation ?? undefined,
    verificationReason: res.verification_reason ?? undefined,
    vlmModelUsed: res.vlm_model_used ?? undefined,
    cvDiseaseName: res.cv_disease_vi ?? undefined,
    cvConfidence: res.cv_confidence ?? undefined,
    inferenceTimeMs: res.inference_time_ms,
    perModelVotes: (res.per_model_predictions ?? []).map((item) => ({
      modelId: item.model_id,
      modelName: item.model_name,
      diseaseName: item.disease_vi || item.disease,
      confidence: item.confidence,
    })),
    alternatives: (res.all_probabilities ?? [])
      .filter((item) => item.class_id !== res.class_id && item.confidence > 0.001)
      .slice(0, 3)
      .map((item) => ({
        classId: item.class_id,
        diseaseName: item.disease_vi || item.disease,
        confidence: item.confidence,
      })),
  };

  const info = DISEASES.find((d) => d.classId === res.class_id);
  if (isTeaLeaf === false || !info) {
    return {
      ...measured,
      diseaseId: isTeaLeaf ? 'uncertain' : 'not-tea-leaf',
      diseaseName: res.disease_vi || (isTeaLeaf ? 'Chưa xác định rõ trong 7 lớp bệnh' : 'Không phải ảnh lá chè'),
      scientificName: isTeaLeaf ? 'Camellia sinensis' : 'Ngoài phạm vi nhận diện',
      isHealthy: false,
      severity: 'medium',
      description:
        res.verification_reason ||
        (isTeaLeaf
          ? 'Đặc điểm trên ảnh chưa khớp rõ với một trong 7 lớp bệnh đã huấn luyện.'
          : 'Ảnh tải lên không giống ảnh chụp lá chè thật. Vui lòng chụp lại cận cảnh lá chè để nhận diện.'),
      symptoms: [],
      causes: [],
      treatment: [],
      prevention: [],
    };
  }
  return { ...info, ...measured, diseaseName: res.disease_vi || info.diseaseName };
}

/** Phần kết quả nhận diện cần gửi kèm câu hỏi. Trả về undefined khi ảnh không thuộc 7 lớp. */
export function toImageDiagnosis(prediction: DiseasePrediction): ImageDiagnosis | undefined {
  if (prediction.classId === undefined || prediction.classId < 0) return undefined;
  return {
    classId: prediction.classId,
    diseaseName: prediction.diseaseName,
    status: prediction.verificationStatus ?? 'cv_only',
    confidence: prediction.confidence,
    alternatives: (prediction.alternatives ?? []).flatMap((item) =>
      item.classId === undefined ? [] : [{ classId: item.classId, confidence: item.confidence }]
    ),
  };
}
