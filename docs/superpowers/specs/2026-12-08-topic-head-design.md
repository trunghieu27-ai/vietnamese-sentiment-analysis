# Thiết kế: Gắn chủ đề bằng đầu phân loại trên encoder PhoBERT đóng băng

Ngày: 2026-12-08 · Trạng thái: chờ duyệt

## Mục đích

Ngoài cảm xúc, hệ thống cho biết câu đang nói về **chủ đề** nào. UIT-VSFC có sẵn cột `topic` gồm 4 nhãn:

| ID | Nhãn |
|---|---|
| 0 | Giảng viên |
| 1 | Chương trình học |
| 2 | Cơ sở vật chất |
| 3 | Khác |

Đây là bước 1. Bước 2 (tách câu nhiều chủ đề thành từng vế, mỗi vế có chủ đề và cảm xúc riêng) làm sau và dùng lại kết quả của bước này.

## Mục tiêu / Không làm / Thất bại nếu

**Mục tiêu**
- Mỗi câu được trả về 1 chủ đề kèm xác suất.
- Hiển thị chủ đề trên app, CLI `predict` và trong báo cáo `evaluate`.

**Không làm** (ở bước này)
- Tách vế hoặc xử lý câu nhiều chủ đề.
- Dashboard tổng hợp theo chủ đề.
- Train lại mô hình cảm xúc.

**Thất bại nếu**
- Mô hình cảm xúc v2 bị thay đổi: trọng số, dự đoán, hay số liệu 0.841 không còn tái lập được.
- App chậm hẳn đi vì phải chạy thêm một lượt PhoBERT.

## Các cách đã cân nhắc

| Cách | Mô tả | Đánh đổi |
|---|---|---|
| A | Fine-tune một PhoBERT mới cho chủ đề | Chính xác nhất, nhưng phải chạy 2 mô hình và train khoảng 1 giờ |
| B | Một PhoBERT, hai đầu ra | Phải train lại mô hình cảm xúc, nên mất kết quả đã kiểm định |
| C | Chỉ dùng TF-IDF + SVM | Rẻ, nhưng yếu ở các câu không có từ khóa rõ |
| **D (đã chọn)** | Đóng băng encoder của PhoBERT cảm xúc v2, chỉ train một đầu phân loại chủ đề nhỏ | Một lượt chạy cho ra cả 2 kết quả, train vài phút, v2 giữ nguyên. Đổi lại, độ chính xác chủ đề có thể thấp hơn A vì encoder đã được tối ưu cho cảm xúc |

Người dùng chọn D.

## Thiết kế

**1. Đặc trưng**
- Lấy hidden state lớp cuối tại token `<s>` (768 chiều) của PhoBERT v2 (`models/phobert`). Đây cũng là vector mà đầu phân loại cảm xúc đang dùng.
- Encoder đóng băng, nên đặc trưng của train/val/test chỉ cần tính **một lần** rồi cache lại.
- *Quyết định của Claude:* so thêm phương án mean-pooling trên toàn bộ token, rồi chọn phương án tốt hơn theo validation.

**2. Đầu phân loại**
- *Quyết định của Claude:* dùng `LogisticRegression` của sklearn (softmax 4 lớp) trên đặc trưng đã chuẩn hóa (`StandardScaler`).
- Lưới tham số: `C ∈ {0.01, 0.1, 1, 10}` × `class_weight ∈ {None, balanced}`.
- Tiêu chí chọn: Macro-F1 trên validation. Khi bằng nhau thì xét F1 của lớp Cơ sở vật chất, vì lớp này chỉ có 497 câu train.
- Lý do chọn LR: train nhanh, có `predict_proba` sẵn, và không cần thêm vòng lặp PyTorch.

**3. Mốc so sánh**
- TF-IDF + LinearSVC cho chủ đề, dùng cùng cấu hình TF-IDF hiện có, chỉ đổi nhãn.
- Mốc này chỉ dùng để báo cáo. App không dùng nó.

**4. Đánh giá**
- `evaluate` thêm bảng chủ đề cho cả hai mô hình (head PhoBERT và SVM): Macro-F1, accuracy, F1 từng lớp, confusion matrix.
- Thêm paired bootstrap head PhoBERT so với SVM.
- Tập test chỉ chạy một lần, sau khi đã chọn xong.

**5. Artifact**
- Lưu vào `models/phobert_topic/`, gồm `topic_head.joblib` và `metadata.json`.
- Metadata ghi:
  - `run_id` của mô hình cảm xúc nền;
  - sha256 của `model.safetensors`;
  - kiểu pooling;
  - siêu tham số đã chọn;
  - phiên bản tiền xử lý.
- Khi nạp, nếu mã băm không khớp với mô hình cảm xúc hiện tại thì báo lỗi rõ ràng. Lý do: train lại mô hình cảm xúc sẽ làm đặc trưng thay đổi và head chủ đề cũ mất tác dụng.
- Chỉ commit `metadata.json`, giống với `models/phobert`.

**6. Suy luận**
- Pipeline PhoBERT chạy **một** lượt forward, lấy cả logits cảm xúc lẫn hidden state. Đầu ra cảm xúc giữ nguyên như hiện tại.
- Nếu có head chủ đề, kết quả thêm các trường `topic`, `topic_label` và `topic_probabilities`.
- Thiếu head chủ đề thì mọi thứ chạy như cũ.

**7. App**
- Chế độ PhoBERT: thẻ kết quả thêm dòng "Chủ đề: Cơ sở vật chất", kèm thanh xác suất cho 4 chủ đề.
- Chế độ Linear SVM: không hiển thị chủ đề. Thay vào đó có dòng gợi ý chọn PhoBERT để xem chủ đề.

**8. CLI**
- `src.predict --model models/phobert` tự động nạp `models/phobert_topic/` nếu thư mục này tồn tại, và in thêm chủ đề.

## Ràng buộc

- Không sửa file nào trong `models/phobert/`.
- Dự đoán cảm xúc trên test phải giống hệt trước khi thêm chủ đề. Có test kiểm tra điều này.
- Mọi test chạy offline bằng mô hình giả nhỏ. Head chủ đề trong test được train trên đặc trưng giả.

## Để lại cho người làm

Tên hàm và lớp cụ thể, cách cache đặc trưng (khuyến nghị dùng `.npy` trong `data/processed/`, có ghi kèm `run_id`), và bố cục chi tiết của thẻ chủ đề trên app.

## Rủi ro đã biết

- Lớp Cơ sở vật chất ít dữ liệu và gần như toàn câu chê. Head chủ đề có thể nhầm lẫn giữa "chê" và "cơ sở vật chất".
- Lớp "Khác" vốn nhiễu, F1 dự kiến thấp.
- Nếu D thấp hơn mốc SVM quá nhiều, báo cáo sẽ nêu rõ và đề xuất chuyển sang A.
