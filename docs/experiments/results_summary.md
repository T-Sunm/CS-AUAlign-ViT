# Tổng hợp kết quả thí nghiệm

## Phạm vi so sánh

Phần chính dùng split ExpW hiện tại với 30.370 ảnh test. Source-only dùng
checkpoint học trên RAF-DB và không qua adaptation. Các run POST chọn `best.pt`
theo accuracy trên ExpW validation trước khi đánh giá trên test; mỗi run mới
có một seed, 42. Các metric dưới đây được tính từ confusion matrix bằng cùng
hàm đánh giá.

Kết quả trên split test cũ gồm 8.062 ảnh nằm trong phụ lục và không được so
trực tiếp với bảng trên split hiện tại. Linear probe là diagnostic có giám sát
trên ExpW validation, nên cũng được báo cáo riêng.

## Source-only: đối chứng trước adaptation

Swin-T và source prototypes từ `runs/source-pretraining-val/best.pt` được dùng
trực tiếp để inference trên 30.370 ảnh ExpW test hiện tại. Nhãn ExpW chỉ dùng
để tính metric.

| Accuracy | Balanced accuracy | Fear recall | Disgust recall | Macro-F1 | Weighted-F1 |
|---:|---:|---:|---:|---:|---:|
| 62,32% | 45,37% | 9,84% (37/376) | 17,01% (233/1.370) | 44,45% | 61,94% |

Model chỉ dự đoán Fear 178 lần trong 30.370 ảnh. Fear và Disgust đã khó nhận
diện ở source-only. Điều này xác lập mức nền trước adaptation, nhưng chưa cho
biết POST làm hai lớp này tốt lên hay xấu đi: hiện chưa có E0 trên cùng split.

`runs/source-only/expw_test_current/metrics.json` lưu metric, confusion matrix
và số dự đoán từng lớp; `probabilities.csv` cùng thư mục lưu xác suất bảy lớp
cho từng ảnh.

## Các run adaptation trên ExpW test hiện tại

| Phương án | Checkpoint epoch | Accuracy | Balanced accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| **E1 — AU attention** | 53 | **66,66%** | 44,65% | **45,07%** | 64,85% |
| E2 — AU alignment | 22 | 66,58% | 44,89% | 44,68% | **64,97%** |
| E3 — AU attention + AU alignment | 51 | 63,74% | 43,50% | 43,52% | 61,96% |
| E4 — AU alignment shuffled | 52 | 65,90% | **45,33%** | 44,86% | 64,47% |
| Class prototype + STR | 23 | 65,86% | 43,29% | 43,94% | 63,84% |
| Class prototype không STR | 16 | 66,52% | 43,39% | 43,75% | 64,33% |

E1 đạt accuracy và macro-F1 cao nhất. E2 nhỉnh hơn về weighted-F1, còn E4
đứng đầu balanced accuracy. Chênh lệch accuracy giữa E1 và E2 là 0,08 điểm
phần trăm. E3 thấp hơn E2 2,84 điểm accuracy và thấp hơn ở cả ba metric còn
lại.

E4 là phép kiểm soát có AU alignment shuffled. Balanced accuracy của E4 cao
hơn E2 0,44 điểm, nên kết quả này chưa cho thấy lợi ích riêng của việc ghép
đúng AU với từng ảnh. Với class prototype, bản không STR có accuracy cao hơn
0,66 điểm nhưng macro-F1 thấp hơn 0,20 điểm. Cả hai `best.pt` được chọn trước
đợt STR đầu tiên ở epoch 25 (epoch 23 và 16), nên không thể quy chênh lệch
giữa chúng cho ảnh STR được thêm sau đó.

Hiện chưa có E0 trên split này để tính mức cải thiện so với POST baseline.

### Protocol và artifact

Cả sáu run trong bảng chính dùng batch size 64, tối đa 100 epoch và seed 42.
E1 tiếp tục từ checkpoint epoch 6. Năm run còn lại train lại phần adaptation
từ source checkpoint. Các kết quả test nằm tại:

| Run | `expw_test.json` |
|---|---|
| E1 | `runs/adaptation/newsplit-e1-seed42-20261207-171356/expw_test.json` |
| E2 | `runs/adaptation/newsplit-e2-seed42-20261207-182411/expw_test.json` |
| E3 | `runs/adaptation/newsplit-e3-seed42-20261207-182411/expw_test.json` |
| E4 | `runs/adaptation/newsplit-e4-seed42-20261207-182411/expw_test.json` |
| Class prototype + STR | `runs/adaptation/newsplit-class_str-seed42-20261207-182411/expw_test.json` |
| Class prototype không STR | `runs/adaptation/newsplit-class_no_str-seed42-20261207-182411/expw_test.json` |

## Frozen features và linear probe (Diagnostic 3)

Diagnostic này kiểm tra liệu features còn thông tin để nhận diện Fear và
Disgust khi thay bộ phân loại. ExpW validation hiện tại được chia theo
`group_id` thành 12.815 ảnh học probe và 12.814 ảnh đánh giá. Features của mỗi
model được đóng băng; probe gồm `StandardScaler` và logistic regression cân
bằng lớp với `C=1`. Head gốc và probe được đo trên cùng 12.814 ảnh đánh giá.

| Model | Macro-F1 head | Macro-F1 probe | Fear recall head → probe | Disgust recall head → probe |
|---|---:|---:|---:|---:|
| Source-only | 46,04% | 38,94% | 14,65% → 13,38% | 19,42% → 24,36% |
| E0, checkpoint split trước | 47,10% | 40,68% | 16,56% → 15,29% | 16,87% → 25,38% |
| E2, checkpoint split trước | 45,58% | 40,83% | 4,46% → 15,92% | 13,97% → 22,83% |

Probe tăng recall của Disgust ở cả ba model và tăng recall Fear ở E2, nhưng
macro-F1 giảm ở cả ba. Kết quả gợi ý features E2 còn một phần tín hiệu Fear
mà head gốc chưa khai thác, nhưng probe này chưa cải thiện hiệu năng tổng thể.
E4 chưa được đánh giá vì file `best.pt` của run E4 trên split trước không còn
ở đường dẫn đã ghi trong artifact.

`runs/diagnostics/representation_probe_current_validation/report.json` lưu
metric và confusion matrix; cùng thư mục có `diagnostic_split.csv` và ba file
`*_features.npz`. Đây là diagnostic có giám sát, không phải kết quả UDA để đưa
vào bảng test. Do ExpW đã được chia lại, split chẩn đoán hiện tại chưa được
xác minh là tách khỏi dữ liệu adaptation hoặc model selection của các
checkpoint E0/E2 cũ. Vì vậy, chưa nên dùng bảng này để kết luận nhân quả về
chất lượng representation giữa các run.

## Phụ lục: các run chưa đánh giá trên split hiện tại

Những kết quả dưới đây dùng tập test trước đó gồm 8.062 ảnh. Chúng được giữ
để tra cứu từng run. Bảng xếp hạng ở trên chỉ dùng tập 30.370 ảnh.

| Run | Best epoch | Accuracy | Balanced accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| E0 — POST, không AU | 63 | 63,67% | 42,98% | 44,20% | 62,27% |
| E1 — Hybrid AU attention | 19 | 64,30% | 42,57% | 43,95% | 62,65% |
| E2 — Hybrid AU alignment | 49 | 64,96% | 44,04% | 44,46% | 63,73% |
| E3 — Hybrid AU (Py-Feat/OpenGraphAU) | 15 | 64,57% | 44,54% | 44,20% | 62,90% |
| E3-no-STR | 34 | 65,78% | 44,12% | 43,39% | 63,81% |
| G1 với peak threshold 0,8 | 2 | 64,17% | 44,61% | 42,92% | 63,11% |
| G1 bỏ peak gate | 60 | 65,60% | 45,37% | 44,31% | 64,61% |

E0 train 256 epoch với batch size 64. E1/E2 Hybrid AU dùng batch size 45.
E3 Hybrid AU, E3-no-STR và hai bản G1 dùng batch size 64. Các run này train
tối đa 100 epoch.
E0 được chọn theo validation accuracy. Báo cáo này chưa kiểm tra liệu một
checkpoint E0 khác có balanced accuracy hoặc macro-F1 trên validation cao hơn.

### Hai bản G1 trên split trước

| Metric | Có peak gate | Bỏ peak gate | Thay đổi |
|---|---:|---:|---:|
| Accuracy | 64,17% | **65,60%** | **+1,44 điểm %** |
| Balanced accuracy | 44,61% | **45,37%** | **+0,76 điểm %** |
| Macro-F1 | 42,92% | **44,31%** | **+1,39 điểm %** |
| Weighted-F1 | 63,11% | **64,61%** | **+1,50 điểm %** |

| Lớp | Có peak gate | Bỏ peak gate | Thay đổi |
|---|---:|---:|---:|
| anger | 52,34% | 52,05% | −0,29 điểm % |
| disgust | 13,02% | 11,54% | −1,48 điểm % |
| fear | 0,00% | 1,77% | +1,77 điểm % |
| happiness | 88,57% | 87,01% | −1,56 điểm % |
| neutral | 60,70% | 65,06% | **+4,36 điểm %** |
| sadness | 40,60% | 45,09% | **+4,49 điểm %** |
| surprise | 57,03% | 55,09% | −1,94 điểm % |

Bỏ peak gate cải thiện bốn metric tổng hợp, chủ yếu nhờ neutral và sadness.
Fear tăng từ 0 lên 2/113 ảnh đúng (1,77%). Disgust giảm từ 13,02% xuống
11,54% recall.

### Coverage của class-conditional AU alignment

Audit này kiểm tra khả năng mở rộng E2 Hybrid AU từ 12 centroid AU thành 84
centroid `(class, AU)`. Dữ liệu lấy từ checkpoint cuối epoch 100, gồm 12.016
ảnh source sau STR và 65.948 ảnh target. Pseudo-label gần nhất trong checkpoint
được làm mới ở epoch 90. Phép đo mô phỏng 10.000 cặp batch với batch size 45,
dùng AU intensity, validity và landmark mask thật. Một cặp được tính là hợp lệ
khi Kish effective sample size đạt ít nhất 8 ở cả source và target.

| Class | AU1 | AU2 | AU4 | AU5 | AU6 | AU9 | AU12 | AU15 | AU17 | AU20 | AU25 | AU26 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| anger | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| disgust | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fear | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| happiness | 83,79 | 56,34 | 90,14 | 76,15 | 96,30 | 96,27 | 96,51 | 95,44 | 96,48 | 83,44 | 96,22 | 83,15 |
| neutral | 7,07 | 2,42 | 14,99 | 14,68 | 0,76 | 7,16 | 0,23 | 23,60 | 46,77 | 0 | 0,10 | 6,04 |
| sadness | 0 | 0 | 0,01 | 0 | 0 | 0 | 0 | 0,01 | 0,04 | 0 | 0 | 0,01 |
| surprise | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Các giá trị trong bảng là phần trăm batch mà cặp `(class, AU)` đạt ngưỡng.
Chỉ 27/84 cặp xuất hiện ít nhất một lần. Trong đó, 20 cặp đạt coverage từ
1% và 16 cặp đạt từ 10%. Trung bình mỗi batch có 11,74/84 cặp hợp lệ. Nếu
chỉ dùng pseudo-label tin cậy, con số này là 11,69/84. Ma trận hầu như không
đổi.

| Phân vị | 25% | 50% | 75% | 90% | 95% | 99% |
|---|---:|---:|---:|---:|---:|---:|
| `min(n_eff_source, n_eff_target)` | 1,00 | 1,93 | 4,17 | 9,77 | 11,91 | 14,62 |

Ba phần tư số quan sát `(batch, class, AU)` có effective sample size không quá
4,17, thấp hơn nhiều so với ngưỡng 8. Coverage đáng kể chỉ xuất hiện ở
happiness và một phần neutral.

### Độ tin cậy của pseudo-label theo class

| Class | Tổng pseudo-label | Tin cậy | Tỷ lệ tin cậy |
|---|---:|---:|---:|
| anger | 3.189 | 3.060 | 95,95% |
| disgust | 4.435 | 4.132 | 93,17% |
| fear | 547 | 118 | 21,57% |
| happiness | 28.436 | 28.263 | 99,39% |
| neutral | 19.620 | 19.368 | 98,72% |
| sadness | 5.234 | 5.057 | 96,62% |
| surprise | 4.487 | 4.338 | 96,68% |

Tỷ lệ tin cậy chung là 97,56%, nhưng fear chỉ có 118 pseudo-label tin cậy.
Với batch size 45, số mẫu fear tin cậy kỳ vọng trong một target batch chỉ
khoảng 0,08. Class-conditional alignment tính trực tiếp trong batch vì thế sẽ
chủ yếu tối ưu happiness và neutral. Nếu tiếp tục hướng này, centroid cần được
tích lũy qua nhiều batch bằng memory bank hoặc EMA, kèm coverage gate cho từng
cặp `(class, AU)`.

### Artifact của các run trên split trước

| Run | Test artifact |
|---|---|
| E0 | `runs/adaptation/run-001/expw_test.json` |
| E1 Hybrid AU | `runs/adaptation/e1-attention-hybrid-au-100epochs-seed42/expw_test.json` |
| E2 Hybrid AU | `runs/adaptation/e2-alignment-hybrid-au-100epochs-seed42/expw_test.json` |
| E3 Hybrid AU | `runs/adaptation/e3-hybrid-au-100epochs-seed42/expw_test.json` |
| E3-no-STR | `runs/adaptation/e3-both-no-str-100epochs-seed42/expw_test.json` |
| G1 với peak gate | `runs/adaptation/g1-heatmap-100epochs-exploratory-seed42/expw_test.json` |
| G1 bỏ peak gate | `runs/adaptation/g1-no-peak-gate-100epochs-seed42/expw_test.json` |

## Việc còn lại

1. Huấn luyện E0 với split hiện tại rồi đánh giá trên 30.370 ảnh test nếu cần
   so tác động của adaptation với Source-only. Checkpoint E0 cũ dùng split khác.
2. Hoàn tất Diagnostic 3 với E4 và kiểm tra tập chẩn đoán độc lập với dữ liệu
   adaptation/model selection trước khi diễn giải chênh lệch giữa các run.
3. Nếu cần đưa hybrid AU, E3-no-STR hoặc G1 vào bảng chính, huấn luyện lại theo
   split hiện tại trước khi đánh giá trên cùng test.
4. Chạy E5 nếu vẫn cần control attention shuffled hoàn chỉnh.
5. Không dùng thêm ExpW test để chọn hyperparameter. Mọi quyết định tiếp theo
   cần dựa trên train diagnostics và ExpW validation.
