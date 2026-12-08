# Thiết kế: PhoBERT đa tác vụ (cảm xúc + chủ đề), bổ sung dữ liệu cơ sở vật chất, tách câu nhiều chủ đề

Ngày: 2026-12-08 · Trạng thái: người dùng đã duyệt hướng làm ("tự viết dữ liệu, triển khai luôn")

## Mục đích

Từ một câu như "Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém", hệ thống phải trả ra **cảm xúc riêng cho từng chủ đề**: Giảng viên → Tích cực, Cơ sở vật chất → Tiêu cực.

Thiết kế này thay cho cách D (đầu chủ đề trên encoder đóng băng). Trên test, cách D đạt Macro-F1 0.711, thua TF-IDF + SVM (0.737).

## Kết quả khảo sát dữ liệu (2026-12-08)

- **Cơ sở vật chất rất ít câu khen.** Train có 474 câu chê, 10 câu trung lập, chỉ 13 câu khen. Validation không có câu khen nào.
- **Câu nhiều chủ đề có thật nhưng không được gán nhãn theo từng chủ đề.** 7,3% số câu có từ nối tương phản. Khoảng 200 câu vừa có từ nối vừa nhắc từ hai nhóm chủ đề trở lên. Tuy vậy mỗi câu chỉ có một nhãn chủ đề và một nhãn cảm xúc.
- **Không có bộ dữ liệu ABSA giáo dục tiếng Việt công khai.** UIT-ViSFD, UIT-ABSA, VLSP 2018 đều thuộc lĩnh vực khác.
- **Mức tham chiếu từ tài liệu:** PhoBERT fine-tune cho chủ đề trên UIT-VSFC đạt F1 khoảng 0.80.

## Các cách đã cân nhắc

| Phần | Đã chọn | Đã loại |
|---|---|---|
| **Mô hình** | Một PhoBERT, hai đầu ra (3 cảm xúc + 4 chủ đề), fine-tune toàn bộ với loss = CE_cảm xúc + CE_chủ đề | Hai PhoBERT riêng: chạy gấp đôi. Cách D: thua SVM |
| **Câu nhiều chủ đề** | Tách vế theo quy tắc, phân loại từng vế, vế không có từ chỉ chủ đề thì thừa hưởng chủ đề vế trước, gộp các vế cùng chủ đề rồi phân loại cảm xúc cho phần gộp | Tự ghép câu đơn để train mô hình ABSA: dễ học mẹo. Gọi LLM qua API: không offline, tốn phí |
| **Dữ liệu** | Claude tự viết: người dùng không có dữ liệu thật | — |

## Dữ liệu mới (do Claude viết, giới hạn này phải ghi rõ trong báo cáo)

- `data/augment/facility_train.csv`
  - 150 câu cơ sở vật chất: 80 khen, 40 chê, 30 trung lập.
  - **Chỉ thêm vào train.** Train dùng chung cho cả mô hình đa tác vụ lẫn mốc SVM chủ đề.
- `data/augment/facility_probe.csv`
  - 30 câu, viết khác với bộ train.
  - Chỉ dùng để thử: đo cả cảm xúc lẫn chủ đề.
- `data/augment/multi_topic_eval.csv`
  - 80 câu có nhãn theo từng chủ đề (`aspects` = `topic:sentiment;...`): 65 câu nhiều chủ đề và 15 câu đối chứng một chủ đề.
  - Chỉ dùng để đánh giá. Không dùng để train, không dùng để chỉnh quy tắc tách vế.
- **Chống rò rỉ:** câu bổ sung vào train không được trùng với validation, test hay các bộ thử.

## Huấn luyện và chọn mô hình

- **Siêu tham số:** giữ nguyên như v2 (lr 2e-5, batch 32, 6 epoch, patience 2, fp16).
- **Lưới thử:** trọng số lớp cho chủ đề ∈ {None, balanced} × seed {42, 43, 44}, tổng 6 lần chạy. Phần cảm xúc không dùng trọng số lớp, vì DL01 đã thắng.
- **Early stopping:** theo trung bình Macro-F1 cảm xúc và Macro-F1 chủ đề trên validation.
- **Ngưỡng bảo vệ cảm xúc (chốt trước khi train):** cấu hình chỉ được chấp nhận nếu Macro-F1 cảm xúc trung bình trên validation qua các seed ≥ 0.8706. Mốc này bằng trung bình DL01 của v2 (0.8760) trừ độ lệch chuẩn giữa các seed (0.0054).
  - Trong các cấu hình đạt ngưỡng, chọn cấu hình có trung bình Macro-F1 chủ đề trên validation cao nhất, rồi chọn seed tốt nhất (theo trung bình hai Macro-F1).
  - Nếu không cấu hình nào đạt ngưỡng: v2 vẫn là mô hình chính, mô hình đa tác vụ chỉ được báo cáo.
- **Hiệu chỉnh xác suất:** fit temperature riêng cho cảm xúc và cho chủ đề trên validation.
- **Thay mô hình chính:** nếu mô hình đa tác vụ đạt ngưỡng, nó trở thành `models/phobert`, còn v2 được sao lưu sang `models/phobert_v2`. Mô hình luôn được train ra `models/phobert_mt` trước.
- **Mốc so sánh:** TF-IDF + SVM chủ đề, train lại trên cùng tập train đã bổ sung dữ liệu.

## Suy luận

- `TransformerSentimentPipeline` hỗ trợ kiến trúc đa tác vụ, nhận biết qua `metadata.architecture == "multitask"`.
- Thêm thuộc tính `has_topic`.
- `predict_topic_proba` lấy kết quả từ đầu chủ đề của mô hình đa tác vụ, hoặc từ cách D nếu còn.
- `src/aspects.py` (không phụ thuộc torch) có hai hàm `split_clauses` và `analyze_aspects`.
  - `predict_comment` thêm trường `aspects`: danh sách `{topic, topic_vi, sentiment, sentiment_vi, text, confidence}`.
  - **Câu chỉ có một nhóm chủ đề thì dùng kết quả của cả câu.** Nhờ vậy dự đoán cảm xúc cho câu đơn chủ đề không đổi.
- **App:** thẻ "Theo chủ đề" hiển thị mỗi chủ đề kèm nhãn cảm xúc và đoạn câu tương ứng.

## Đánh giá

- **Tập test chuẩn:** cảm xúc và chủ đề, gồm Macro-F1 và F1 từng lớp, kèm bootstrap so với SVM.
- **Bộ thử cơ sở vật chất:** độ chính xác cảm xúc và chủ đề.
- **Bộ đánh giá nhiều chủ đề:**
  - P/R/F1 cho việc phát hiện chủ đề và cho cặp (chủ đề, cảm xúc);
  - tỉ lệ câu khớp hoàn toàn;
  - so với mốc "cả câu một chủ đề".

## Không làm

Huấn luyện mô hình ABSA, gán nhãn lại UIT-VSFC, dashboard tổng hợp.
