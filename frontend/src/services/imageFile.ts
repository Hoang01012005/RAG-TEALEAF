const MAX_BYTES = 10 * 1024 * 1024;
const PREVIEW_SIDE = 720;
/** Các loại ảnh máy chủ nhận. */
export const IMAGE_ACCEPT = 'image/jpeg,image/png,image/webp';
const TYPE_BY_EXTENSION: Record<string, string> = {
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  png: 'image/png',
  webp: 'image/webp',
};

/** Kiểm tra ảnh ngay khi chọn, để không phải chờ máy chủ từ chối. Trả về câu báo lỗi, hoặc null nếu dùng được. */
export function imageProblem(file: File): string | null {
  if (!IMAGE_ACCEPT.split(',').includes(withType(file).type)) {
    return 'Chỉ nhận ảnh JPG, PNG hoặc WEBP. Ảnh HEIC của iPhone cần đổi sang JPG trước.';
  }
  if (file.size === 0) return 'Tệp ảnh bị rỗng, vui lòng chọn ảnh khác.';
  if (file.size > MAX_BYTES) return 'Ảnh quá lớn, vui lòng chọn ảnh dưới 10MB.';
  return null;
}

/** Có máy không ghi loại tệp, khi đó suy ra từ đuôi tên tệp. */
export function withType(file: File): File {
  if (file.type && file.type !== 'application/octet-stream') return file;
  const type = TYPE_BY_EXTENSION[file.name.split('.').pop()?.toLowerCase() ?? ''];
  return type ? new File([file], file.name, { type }) : file;
}

/**
 * Ảnh thu nhỏ để hiển thị và lưu lịch sử. Ảnh gốc vẫn được gửi nguyên cho mô hình;
 * nếu lưu ảnh gốc thì vài tấm là đầy bộ nhớ trình duyệt và lịch sử không lưu được nữa.
 */
export async function makePreview(file: File): Promise<string> {
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const scale = Math.min(1, PREVIEW_SIDE / Math.max(image.naturalWidth, image.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
    const context = canvas.getContext('2d');
    if (!context) throw new Error('canvas');
    context.fillStyle = '#ffffff';
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.8);
  } catch {
    throw new Error('Không mở được ảnh này, tệp có thể bị hỏng. Vui lòng chọn ảnh khác.');
  } finally {
    URL.revokeObjectURL(url);
  }
}
