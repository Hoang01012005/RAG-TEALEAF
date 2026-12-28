# 🍃 Tea Leaf Disease Recognition Backend (FastAPI + DenseNet121)

Hệ thống Backend FastAPI hoàn chỉnh phục vụ nhận diện và phân loại bệnh lá chè bằng mô hình Deep Learning **DenseNet121**, được thiết kế để tích hợp trực tiếp với ứng dụng Android Studio viết bằng ngôn ngữ **Kotlin**.

---

## 📑 Mục lục
1. [Báo cáo cấu trúc Checkpoint & Mô hình](#1-báo-cáo-cấu-trúc-checkpoint--mô-hình)
2. [Cấu trúc thư mục dự án](#2-cấu-trúc-thư-mục-dự-án)
3. [Danh mục 7 lớp bệnh lá chè](#3-danh-mục-7-lớp-bệnh-lá-chè)
4. [Quy chuẩn tiền xử lý ảnh (Preprocessing)](#4-quy-chuẩn-tiền-xử-lý-ảnh-preprocessing)
5. [Hướng dẫn cài đặt & chạy trên Windows PowerShell](#5-hướng-dẫn-cài-đặt--chạy-trên-windows-powershell)
6. [Tài liệu API Endpoints](#6-tài-liệu-api-endpoints)
7. [Lệnh kiểm thử (Python & cURL)](#7-lệnh-kiểm-thử-python--curl)
8. [Hướng dẫn tích hợp Android Kotlin (Retrofit & OkHttp)](#8-hướng-dẫn-tích-hợp-android-kotlin-retrofit--okhttp)

---

## 1. Báo cáo cấu trúc Checkpoint & Mô hình

File checkpoint thực tế tại thư mục dự án: `best_densenet121 (1).pth` (Dung lượng: **28,455,702 bytes** ~ 28.5 MB).

Kết quả kiểm tra trực tiếp bằng PyTorch:
- **Kiểu dữ liệu Checkpoint:** `collections.OrderedDict` (chứa trực tiếp `state_dict`, không bọc qua dictionary phụ như `{'model_state_dict': ...}`).
- **Tổng số tensor trọng số:** **727 keys** (Toàn bộ các tầng `features.conv0`, `features.denseblock1-4`, `features.norm5` và `classifier`).
- **Kiến trúc mô hình:** `torchvision.models.densenet121(weights=None)`.
- **Tầng phân loại (Classifier head):**
  - Tầng tuyến tính: `nn.Linear(in_features=1024, out_features=7)`
  - Trọng số: `classifier.weight` (kích thước `[7, 1024]`), `classifier.bias` (kích thước `[7]`).
- **Số lớp đầu ra:** **7 lớp** tương ứng với 7 loại bệnh/trạng thái lá chè.
- **Tương thích nạp mô hình:** Nạp thành công 100% với `model.load_state_dict(checkpoint, strict=True)` (0 missing keys, 0 unexpected keys).

---

## 2. Cấu trúc thư mục dự án

```text
nhandienlache/
├── best_densenet121 (1).pth   # File checkpoint trọng số mô hình gốc (giữ nguyên)
├── config.py                  # Cấu hình cài đặt, biến môi trường và metadata 7 lớp bệnh
├── schemas.py                 # Pydantic Schemas định nghĩa cấu trúc Request & Response
├── model_loader.py            # Quản lý khởi tạo DenseNet121, nạp checkpoint và suy luận
├── main.py                    # Ứng dụng FastAPI, middleware CORS, định tuyến endpoints
├── test_api.py                # Script tự động kiểm thử toàn diện các API (In-memory & Live)
├── requirements.txt           # Danh sách thư viện Python cần thiết
├── .env.example               # Mẫu cấu hình file biến môi trường
├── .gitignore                 # Cấu hình bỏ qua các file thừa khi commit git
└── README.md                  # Hướng dẫn chi tiết dự án và tích hợp Android
```

---

## 3. Danh mục 7 lớp bệnh lá chè

Dữ liệu huấn luyện gốc từ bộ dữ liệu **TeaLeafBD** (trích xuất chính xác 100% theo thứ tự thư mục từ notebook huấn luyện `DenseNet121.ipynb`):

| Class ID | Tên bệnh gốc (English) | Tên bệnh tiếng Việt | Thư mục dataset gốc | Triệu chứng & tác nhân |
|:---:|:---|:---|:---|:---|
| **0** | **Tea algal leaf spot** | Bệnh đốm rong (tảo) | `1. Tea algal leaf spot` | Do tảo *Cephaleuros virescens* gây ra. Xuất hiện các đốm nhung màu cam nâu/xanh xám hình tròn trên lá chè. |
| **1** | **Brown Blight** | Bệnh thối nâu lá | `2. Brown Blight` | Do nấm *Colletotrichum camelliae* gây ra. Vết bệnh màu nâu loang dần từ mép hoặc chóp lá vào trong. |
| **2** | **Gray Blight** | Bệnh chấm xám lá | `3. Gray Blight` | Do nấm *Pestalotiopsis theae* gây ra. Đốm màu xám tro viền nâu đậm có vòng tròn đồng tâm và chấm đen li ti. |
| **3** | **Helopeltis** | Bọ xít muỗi hại chè | `4. Helopeltis` | Do bọ xít muỗi *Helopeltis theivora* chích hút nhựa búp và lá non, vết chích úng nước sau biến thành màu nâu đen. |
| **4** | **Red spider** | Nhện đỏ hại chè | `5. Red spider` | Do nhện đỏ *Oligonychus coffeae* chích hút diệp lục, mặt trên lá biến thành màu nâu đồng, khô ráp, rụng sớm. |
| **5** | **Green mirid bug** | Bọ xít xanh / Bọ cánh tơ | `6. Green mirid bug` | Rầy xanh / bọ xít xanh chích hút búp chè non và gân chính, khiến mép lá xoăn lại, cháy khô hình vòm cung. |
| **6** | **Healthy leaf** | Lá chè khỏe mạnh | `7. Healthy leaf` | Lá chè bình thường, không có dấu hiệu nhiễm nấm bệnh hay vết chích hút của sâu hại. |

---

## 4. Quy chuẩn tiền xử lý ảnh (Preprocessing)

Để đảm bảo kết quả suy luận chính xác tuyệt đối như khi huấn luyện:
1. **Hệ màu:** Bắt buộc chuyển đổi về hệ 3 kênh màu **RGB** (`image.convert("RGB")`).
2. **Kích thước ảnh:** Resize trực tiếp về `(224, 224)` bằng `transforms.Resize((224, 224))`.
3. **Chuyển đổi Tensor:** `transforms.ToTensor()` (chuẩn hóa giá trị pixel về dải `[0.0, 1.0]`).
4. **Chuẩn hóa (Normalization):** Chuẩn hóa ImageNet:
   - `mean = [0.485, 0.456, 0.406]`
   - `std = [0.229, 0.224, 0.225]`
5. **Chế độ suy luận:** Thực thi trong khối `with torch.inference_mode():` và tính xác suất qua hàm `torch.softmax(logits, dim=1)`.

---

## 5. Hướng dẫn cài đặt & chạy trên Windows PowerShell

### Bước 1: Mở PowerShell và di chuyển đến thư mục dự án
```powershell
cd "d:\Downloads\nhandienlache"
```

### Bước 2: Tạo và kích hoạt môi trường ảo Python (Khuyến nghị)
```powershell
# Tạo môi trường ảo venv
python -m venv venv

# Kích hoạt venv
.\venv\Scripts\Activate.ps1
```
*(Nếu gặp lỗi PowerShell ExecutionPolicy khi kích hoạt, chạy lệnh: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`)*

### Bước 3: Cài đặt các thư viện cần thiết
```powershell
pip install -r requirements.txt
```

> **Lưu ý về CPU / CUDA GPU:**
> - Mặc định cấu hình `DEVICE=cpu` trong `.env` giúp kiểm thử ổn định, nhẹ nhàng trên mọi máy tính văn phòng, laptop (thời gian suy luận chỉ khoảng 70ms - 100ms trên CPU).
> - Nếu máy có card màn hình NVIDIA hỗ trợ CUDA và đã cài PyTorch CUDA, bạn có thể chỉnh trong file `.env` thành `DEVICE=cuda` hoặc `DEVICE=auto`.

### Bước 4: Tạo file cấu hình môi trường `.env`
```powershell
Copy-Item .env.example .env
```

### Bước 5: Khởi động máy chủ FastAPI Uvicorn
```powershell
uvicorn main:app --host 0.0.0.0 --port 8000
```

Sau khi khởi động thành công, màn hình sẽ thông báo:
```text
INFO:     Started server process
INFO:     Waiting for application startup.
...
INFO:     Nạp trọng số thành công! Trạng thái: <All keys matched successfully>
INFO:     Mô hình DenseNet121 đã sẵn sàng phục vụ trên thiết bị: cpu
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

🌐 Truy cập giao diện tài liệu Swagger UI trực quan tại: **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**

---

## 6. Tài liệu API Endpoints

### 1. `GET /` - Thông tin Backend
- **Mô tả:** Trả về thông tin phiên bản, trạng thái dịch vụ và danh sách endpoint.
- **Phản hồi mẫu:**
```json
{
  "app_name": "Tea Leaf Disease Recognition API",
  "version": "1.0.0",
  "status": "running",
  "architecture": "DenseNet121",
  "num_classes": 7,
  "device_configured": "cpu",
  "docs_url": "http://127.0.0.1:8000/docs",
  "endpoints": {
    "info": "GET /",
    "health": "GET /health",
    "classes": "GET /classes",
    "predict": "POST /predict",
    "docs": "GET /docs"
  }
}
```

### 2. `GET /health` - Trạng thái máy chủ & Mô hình
- **Mô tả:** Dùng cho Android app hoặc hệ thống giám sát kiểm tra backend và mô hình đã sẵn sàng nhận request chưa.
- **Phản hồi mẫu:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_path": "best_densenet121 (1).pth",
  "device": "cpu",
  "torch_version": "2.14.1+cpu",
  "cuda_available": false,
  "uptime_seconds": 125.4
}
```

### 3. `GET /classes` - Danh mục 7 lớp bệnh
- **Mô tả:** Trả về danh sách chi tiết 7 lớp bệnh với tên tiếng Anh, tiếng Việt và mô tả.
- **Phản hồi mẫu:**
```json
{
  "total_classes": 7,
  "classes": [
    {
      "class_id": 0,
      "disease": "Tea algal leaf spot",
      "disease_vi": "Bệnh đốm rong (tảo) lá chè",
      "folder_name": "1. Tea algal leaf spot",
      "description": "Bệnh do tảo Cephaleuros virescens gây ra..."
    },
    ...
  ]
}
```

### 4. `POST /predict` - Nhận diện bệnh lá chè
Trước khi phân loại, ảnh đi qua cổng kiểm tra lá chè (`leaf_gate.py`). Ảnh không phải lá chè trả về `class_id = -1`, `is_tea_leaf = false`, `verification_status = "not_tea_leaf"` và lý do trong `verification_reason`. Số đo và cách chỉnh ngưỡng: `data/leaf_gate/README.md`.

- **Content-Type:** `multipart/form-data`
- **Body parameters:** `file` (File ảnh JPG, JPEG, PNG, WEBP; dung lượng <= 10MB).
- **Phản hồi mẫu thành công (HTTP 200):**
```json
{
  "success": true,
  "filename": "my_leaf_image.jpg",
  "class_id": 0,
  "disease": "Tea algal leaf spot",
  "disease_vi": "Bệnh đốm rong (tảo) lá chè",
  "confidence": 0.9842,
  "all_probabilities": [
    {
      "class_id": 0,
      "disease": "Tea algal leaf spot",
      "disease_vi": "Bệnh đốm rong (tảo) lá chè",
      "confidence": 0.9842
    },
    {
      "class_id": 1,
      "disease": "Brown Blight",
      "disease_vi": "Bệnh thối nâu lá chè",
      "confidence": 0.0105
    },
    {
      "class_id": 2,
      "disease": "Gray Blight",
      "disease_vi": "Bệnh chấm xám lá chè",
      "confidence": 0.0031
    },
    {
      "class_id": 3,
      "disease": "Helopeltis",
      "disease_vi": "Bọ xít muỗi hại chè",
      "confidence": 0.0012
    },
    {
      "class_id": 4,
      "disease": "Red spider",
      "disease_vi": "Nhện đỏ hại chè",
      "confidence": 0.0006
    },
    {
      "class_id": 5,
      "disease": "Green mirid bug",
      "disease_vi": "Bọ xít xanh / Bọ cánh tơ hại chè",
      "confidence": 0.0003
    },
    {
      "class_id": 6,
      "disease": "Healthy leaf",
      "disease_vi": "Lá chè khỏe mạnh",
      "confidence": 0.0001
    }
  ],
  "inference_time_ms": 78.5,
  "device_used": "cpu"
}
```

- **Mã lỗi phản hồi chuẩn:**
  - `HTTP 400 Bad Request`: Ảnh bị hỏng hoặc dữ liệu rỗng.
  - `HTTP 413 Payload Too Large`: Kích thước file vượt quá 10MB.
  - `HTTP 415 Unsupported Media Type`: Đuôi file hoặc MIME type không phải định dạng ảnh được hỗ trợ.
  - `HTTP 503 Service Unavailable`: Mô hình chưa nạp hoặc khởi động lỗi.

---

## 7. Lệnh kiểm thử (Python & cURL)

### Cách 1: Chạy script kiểm thử Python tự động
```powershell
# Chạy bộ test in-memory (không cần mở server riêng)
python test_api.py

# Hoặc kiểm thử trực tiếp máy chủ đang chạy:
python test_api.py --url http://127.0.0.1:8000

# Hoặc kiểm thử với một bức ảnh lá chè cụ thể trên máy:
python test_api.py --url http://127.0.0.1:8000 --image "D:\duong_dan_anh\la_che.jpg"
```

### Cách 2: Kiểm thử bằng `curl.exe` trên PowerShell

1. **Kiểm tra thông tin Backend:**
```powershell
curl.exe http://127.0.0.1:8000/
```

2. **Kiểm tra trạng thái sức khỏe:**
```powershell
curl.exe http://127.0.0.1:8000/health
```

3. **Lấy danh sách 7 lớp bệnh:**
```powershell
curl.exe http://127.0.0.1:8000/classes
```

4. **Gửi ảnh nhận diện bệnh (`POST /predict`):**
```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" `
  -H "accept: application/json" `
  -H "Content-Type: multipart/form-data" `
  -F "file=@sample_leaf.jpg"
```

---

## 8. Hướng dẫn tích hợp Android Kotlin (Retrofit & OkHttp)

### 8.1. Địa chỉ IP khi kết nối từ Android tới máy chủ FastAPI

- **Chạy trên Máy ảo Android Studio Emulator:**
  - Địa chỉ IP của máy tính host từ máy ảo là `10.0.2.2`.
  - Base URL: `http://10.0.2.2:8000/`
- **Chạy trên Điện thoại Android thật (Physical Device):**
  - Điện thoại và máy tính phải kết nối **chung một mạng Wi-Fi**.
  - Mở PowerShell gõ `ipconfig` để lấy địa chỉ IPv4 của máy tính (Ví dụ: `192.168.1.15`).
  - Base URL: `http://192.168.1.15:8000/`

---

### 8.2. Cấu hình `build.gradle.kts` (Module :app)
Thêm các thư viện Retrofit, Gson Converter, OkHttp Logging Interceptor và Coroutines:

```kotlin
dependencies {
    // Retrofit & Gson Converter
    implementation("com.squareup.retrofit2:retrofit:2.11.0")
    implementation("com.squareup.retrofit2:converter-gson:2.11.0")

    // OkHttp & Logging Interceptor
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("com.squareup.okhttp3:logging-interceptor:4.12.0")

    // Kotlin Coroutines
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.8.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.0")
}
```

---

### 8.3. Cấu hình `AndroidManifest.xml`
Cần cấp quyền Internet và cho phép lưu lượng HTTP cleartext khi thử nghiệm ở môi trường nội bộ:

```xml
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">

    <!-- 1. Quyền truy cập Internet -->
    <uses-permission android:name="android.permission.INTERNET" />

    <application
        android:allowBackup="true"
        android:icon="@mipmap/ic_launcher"
        android:label="@string/app_name"
        android:roundIcon="@mipmap/ic_launcher_round"
        android:supportsRtl="true"
        android:theme="@style/Theme.TeaLeafDetector"
        <!-- 2. Bắt buộc bật usesCleartextTraffic để gọi được IP HTTP nội bộ -->
        android:usesCleartextTraffic="true">
        
        <activity
            android:name=".MainActivity"
            android:exported="true">
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
        </activity>
    </application>

</manifest>
```

---

### 8.4. Định nghĩa Data Classes trong Kotlin (`TeaLeafModels.kt`)

```kotlin
package com.example.tealeafdetector.data

import com.google.gson.annotations.SerializedName

data class HealthResponse(
    @SerializedName("status") val status: String,
    @SerializedName("model_loaded") val modelLoaded: Boolean,
    @SerializedName("device") val device: String,
    @SerializedName("uptime_seconds") val uptimeSeconds: Double
)

data class ClassProbability(
    @SerializedName("class_id") val classId: Int,
    @SerializedName("disease") val disease: String,
    @SerializedName("disease_vi") val diseaseVi: String,
    @SerializedName("confidence") val confidence: Float
)

data class PredictionResponse(
    @SerializedName("success") val success: Boolean,
    @SerializedName("filename") val filename: String,
    @SerializedName("class_id") val classId: Int,
    @SerializedName("disease") val disease: String,
    @SerializedName("disease_vi") val diseaseVi: String,
    @SerializedName("confidence") val confidence: Float,
    @SerializedName("all_probabilities") val allProbabilities: List<ClassProbability>,
    @SerializedName("inference_time_ms") val inferenceTimeMs: Float,
    @SerializedName("device_used") val deviceUsed: String
)

data class ClassInfo(
    @SerializedName("class_id") val classId: Int,
    @SerializedName("disease") val disease: String,
    @SerializedName("disease_vi") val diseaseVi: String,
    @SerializedName("folder_name") val folderName: String,
    @SerializedName("description") val description: String
)

data class ClassesResponse(
    @SerializedName("total_classes") val totalClasses: Int,
    @SerializedName("classes") val classes: List<ClassInfo>
)
```

---

### 8.5. Định nghĩa Retrofit Interface (`TeaLeafApiService.kt`)

```kotlin
package com.example.tealeafdetector.network

import com.example.tealeafdetector.data.ClassesResponse
import com.example.tealeafdetector.data.HealthResponse
import com.example.tealeafdetector.data.PredictionResponse
import okhttp3.MultipartBody
import retrofit2.Response
import retrofit2.http.GET
import retrofit2.http.Multipart
import retrofit2.http.POST
import retrofit2.http.Part

interface TeaLeafApiService {

    @GET("health")
    suspend fun checkHealth(): Response<HealthResponse>

    @GET("classes")
    suspend fun getClasses(): Response<ClassesResponse>

    @Multipart
    @POST("predict")
    suspend fun predictTeaLeaf(
        @Part file: MultipartBody.Part
    ): Response<PredictionResponse>
}
```

---

### 8.6. Khởi tạo Retrofit Client Singleton (`RetrofitClient.kt`)

```kotlin
package com.example.tealeafdetector.network

import okhttp3.OkHttpClient
import okhttp3.logging.HttpLoggingInterceptor
import retrofit2.Retrofit
import retrofit2.converter.gson.GsonConverterFactory
import java.util.concurrent.TimeUnit

object RetrofitClient {

    // Nếu chạy trên Android Studio Emulator dùng 10.0.2.2
    // Nếu chạy trên thiết bị thật, đổi sang IP LAN máy tính (VD: http://192.168.1.15:8000/)
    private const val BASE_URL = "http://10.0.2.2:8000/"

    private val loggingInterceptor = HttpLoggingInterceptor().apply {
        level = HttpLoggingInterceptor.Level.BODY
    }

    private val okHttpClient = OkHttpClient.Builder()
        .addInterceptor(loggingInterceptor)
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .build()

    val apiService: TeaLeafApiService by lazy {
        Retrofit.Builder()
            .baseUrl(BASE_URL)
            .client(okHttpClient)
            .addConverterFactory(GsonConverterFactory.create())
            .build()
            .create(TeaLeafApiService::class.java)
    }
}
```

---

### 8.7. Hàm tiện ích chuyển đổi `Uri` hoặc `File` sang `MultipartBody.Part` (`FileUtils.kt`)

```kotlin
package com.example.tealeafdetector.util

import android.content.Context
import android.net.Uri
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.MultipartBody
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.InputStream

object FileUtils {

    fun prepareImagePart(context: Context, imageUri: Uri, partName: String = "file"): MultipartBody.Part? {
        val contentResolver = context.contentResolver
        val inputStream: InputStream? = contentResolver.openInputStream(imageUri)
        val bytes = inputStream?.readBytes() ?: return null
        inputStream.close()

        val mimeType = contentResolver.getType(imageUri) ?: "image/jpeg"
        val requestBody = bytes.toRequestBody(mimeType.toMediaTypeOrNull())
        val fileName = "tea_leaf_${System.currentTimeMillis()}.jpg"

        return MultipartBody.Part.createFormData(partName, fileName, requestBody)
    }
}
```

---

### 8.8. Ví dụ gọi API trong `MainActivity.kt` / `ViewModel`

```kotlin
package com.example.tealeafdetector

import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.example.tealeafdetector.network.RetrofitClient
import com.example.tealeafdetector.util.FileUtils
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {

    private lateinit var imgLeaf: ImageView
    private lateinit var btnPickImage: Button
    private lateinit var btnPredict: Button
    private lateinit var progressBar: ProgressBar
    private lateinit var txtResult: TextView

    private var selectedImageUri: Uri? = null

    // Launcher chọn ảnh từ thư viện máy
    private val selectImageLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        uri?.let {
            selectedImageUri = it
            imgLeaf.setImageURI(it)
            btnPredict.isEnabled = true
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imgLeaf = findViewById(R.id.imgLeaf)
        btnPickImage = findViewById(R.id.btnPickImage)
        btnPredict = findViewById(R.id.btnPredict)
        progressBar = findViewById(R.id.progressBar)
        txtResult = findViewById(R.id.txtResult)

        btnPickImage.setOnClickListener {
            selectImageLauncher.launch("image/*")
        }

        btnPredict.setOnClickListener {
            selectedImageUri?.let { uri ->
                uploadImageAndPredict(uri)
            } ?: Toast.makeText(this, "Vui lòng chọn ảnh trước!", Toast.LENGTH_SHORT).show()
        }
    }

    private fun uploadImageAndPredict(imageUri: Uri) {
        val imagePart = FileUtils.prepareImagePart(this, imageUri, "file")
        if (imagePart == null) {
            Toast.makeText(this, "Không thể đọc dữ liệu ảnh!", Toast.LENGTH_SHORT).show()
            return
        }

        progressBar.visibility = View.VISIBLE
        btnPredict.isEnabled = false
        txtResult.text = "Đang nhận diện..."

        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val response = RetrofitClient.apiService.predictTeaLeaf(imagePart)
                withContext(Dispatchers.Main) {
                    progressBar.visibility = View.GONE
                    btnPredict.isEnabled = true

                    if (response.isSuccessful && response.body() != null) {
                        val result = response.body()!!
                        val confidencePercent = String.format("%.2f", result.confidence * 100)
                        
                        txtResult.text = """
                            🍃 Kết quả: ${result.diseaseVi}
                            🔬 Tên gốc: ${result.disease}
                            🎯 Độ tin cậy: $confidencePercent%
                            ⚡ Thời gian xử lý: ${result.inferenceTimeMs} ms
                        """.trimIndent()
                    } else {
                        val errorBody = response.errorBody()?.string()
                        txtResult.text = "Lỗi (${response.code()}): $errorBody"
                    }
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    progressBar.visibility = View.GONE
                    btnPredict.isEnabled = true
                    txtResult.text = "Lỗi kết nối: ${e.localizedMessage}"
                    Toast.makeText(this@MainActivity, "Không kết nối được server!", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }
}
```

---

## 9. Tổng kết & Cam kết chất lượng
- ✅ **Trọng số và kiến trúc:** Khởi tạo DenseNet121 chuẩn xác, nạp thành công 100% checkpoint `best_densenet121 (1).pth` (0 key thiếu/thừa).
- ✅ **Tiền xử lý:** Chuẩn hóa đúng pipeline `(224, 224)` + ImageNet normalization từ notebook huấn luyện gốc.
- ✅ **Thứ tự nhãn:** Khớp 100% thứ tự 7 lớp từ tập dữ liệu huấn luyện TeaLeafBD.
- ✅ **Hiệu năng:** Tối ưu hóa suy luận bằng `torch.inference_mode()`, phản hồi dưới 100ms trên CPU.
- ✅ **Bảo vệ & kiểm soát:** Kiểm tra kích thước file (tối đa 10MB), định dạng MIME, bắt lỗi và ghi log đầy đủ, không trả kết quả giả khi xảy ra lỗi.
- ✅ **Sẵn sàng cho di động:** Cung cấp đầy đủ mã nguồn Retrofit và OkHttp để ứng dụng Android Kotlin tích hợp ngay lập tức.

---

## 10. Chatbot RAG (`POST /chat`)

Chatbot chỉ trả lời theo tài liệu trong `data/processed/chunks.jsonl` (41 đoạn, 2 tài liệu) và luôn ghi nguồn.

Một câu hỏi đi qua bảy bước, mỗi bước là một tệp trong `rag/`:

| Bước | Tệp | Việc làm |
|:---|:---|:---|
| 1. Hiểu câu hỏi | `query_understanding.py`, `lexicon.py`, `vi_text.py` | Nhận ra ý định, tên sâu bệnh, tên thuốc, câu không dấu, câu nối tiếp ("nó trị sao") |
| 1b. Nhớ hội thoại | `memory.py` | Đọc lại cả cuộc trò chuyện: ghi diện tích, tuổi chè, giống, nơi trồng, sâu bệnh, lần phun thuốc; trả lời "nãy giờ tôi hỏi gì", "nói ngắn lại", "giải thích ý thứ hai" |
| 2. Trả lời bằng luật | `replies.py`, `smalltalk.py` | Chào hỏi, tự giới thiệu, hỏi thăm, khen chê, ngoài phạm vi, hỏi pháp lý, nhiễm độc thuốc, tra thuốc dùng chung, ảnh chưa chắc chắn: không gọi LLM |
| 3. Truy xuất và kiểm tra bằng chứng | `retriever.py`, `evidence.py` | Vector E5 + Dual-BM25 + RRF, rồi từ chối nếu tài liệu không đủ |
| 4. Đọc hiểu | `section_router.py`, `data/processed/section_guide.json` | Câu không nêu tên sâu bệnh hay tên thuốc: LLM đọc mục lục, chọn mục cần mở; câu "loại nào..." thì xét từng loại |
| 5. Dựng ngữ cảnh | `context_builder.py`, `prompts.py`, `farm_math.py`, `places.py` | Chọn ít đoạn đúng việc, đổi chỉ dẫn theo kiểu câu hỏi, đổi đơn vị dân gian, tính sẵn lượng phân, đối chiếu tháng, tuổi chè, độ dốc, độ pH |
| 6. Sinh và đối chiếu | `generator.py`, `answer_guard.py` | Đối chiếu số liệu, tên thuốc, mốc 48 giờ với tài liệu; sai thì viết lại một lần, vẫn sai thì trích nguyên văn |
| 7. Hoàn thiện | `safety.py`, `suggestions.py`, `answer_cache.py` | Lưu ý an toàn thuốc, câu hỏi gợi ý, bộ nhớ đệm |

**Chạy:** bật LM Studio, nạp `qwen3.5-4b` (tải `lmstudio-community/Qwen3.5-4B-GGUF`, bản Q4_K_M; context 8192, parallel 2) và mở server cổng 1234 (hoặc đặt `LLM_PROVIDER=gemini` cùng khóa API), sau đó khởi động backend như mục 5.

**Cấu hình** nằm trong `.env` (xem `.env.example`): các ngưỡng `RAG_GATE_*`, `RAG_LLM_ROUTER_ENABLED`, `RAG_ROUTER_TRUST_COVERAGE`, `LMSTUDIO_REASONING_EFFORT` (phải là `none` với Qwen3.5), `RAG_EXTRACTIVE_FALLBACK`, `RAG_ANSWER_CACHE_SIZE`, `LLM_MAX_CONCURRENCY`, `LLM_QUEUE_TIMEOUT_SECONDS`.

**Phản hồi của `/chat`** ngoài `answer`, `sources`, `warnings` còn có `answer_type` (loại phản hồi), `suggestions` (câu hỏi gợi ý) và `resolved_question` (câu hỏi sau khi hệ thống hiểu lại).

**Kiểm thử:**

```powershell
python -m unittest test_rag_pipeline   # kiểm thử phần RAG, không cần LM Studio
python test_api.py                     # kiểm thử toàn bộ API
```

Bộ câu hỏi, kết quả đo và script đo nằm trong `data/benchmark/chatbot/`.
