# AU–CORAL ablation: RAF-DB → ExpW

## 1. Protocol

Thực nghiệm theo [plan baseline AU–CORAL](../tasks/baseline_cd_fer_au_coral.md).
Vòng hiện tại đã hoàn thành M0 và A–D với một seed. AU shuffle và các ablation
tiếp theo chưa chạy.

| Thành phần | Cấu hình thực tế |
|---|---|
| Source initialization | `runs/source-pretraining-val/best.pt`, Swin-T và source prototype head |
| Source train | 10.721 ảnh RAF-DB |
| Source validation | 1.191 ảnh, stratified 10% từ RAF-DB train với seed 42; không trùng source train |
| Target adaptation | 26.214 ảnh ExpW train, không dùng nhãn trong training |
| Target evaluation | 30.370 ảnh ExpW test |
| Batch size | 64 ảnh mỗi domain, training dùng `drop_last` và cycle độc lập hai loader |
| Training | 1.000 optimizer steps, seed 42, FP32 |
| Optimizer | SGD, LR ban đầu 0.001, momentum 0.9, weight decay 0.001, cosine theo step |
| CORAL | λ = 1, bật ở B và D |
| Preprocessing | Resize 224 × 224, ImageNet normalization, horizontal flip khi train |
| Model selection | Source-validation Macro-F1, đánh giá mỗi 100 bước; hòa điểm giữ checkpoint sớm hơn |

A/C tối ưu CE source; B/D thêm CORAL trên embedding đưa vào classifier. A/B
có cùng manifest hashes, source checkpoint hash, danh sách
split, lịch LR và batch hashes ở toàn bộ 1.000 bước. Mỗi run tiêu thụ 64.000
lượt ảnh source và 64.000 lượt ảnh target; ở A, target chỉ được lấy để giữ
lịch dữ liệu tương ứng, không tham gia objective.

Đối chiếu artifact xác nhận source train/validation không trùng ID, partition
khớp RAF-DB train và target adaptation khớp ExpW train. Ba kết quả evaluation
có cùng IDs, nhãn và input hashes. Đây là kiểm tra consistency giữa M0/A/B;
chưa xác nhận toàn bộ protocol tương đương với các run POST cũ.

## 2. Kết quả ExpW test

Macro-F1 là metric chính. Các giá trị trong bảng tính theo phần trăm.

| Run | Objective | Macro-F1 | Accuracy | Balanced accuracy | Weighted-F1 |
|---|---|---:|---:|---:|---:|
| M0 | Source checkpoint gốc | 44,45 | 62,32 | 45,37 | 61,94 |
| A | CE source | 45,68 | 63,70 | 45,51 | 63,26 |
| B | CE source + CORAL | **45,80** | **63,77** | 45,62 | **63,32** |
| C | CE source + AU | 45,53 | 62,51 | **46,28** | 62,66 |
| D | CE source + AU + CORAL | 45,74 | 63,72 | 45,54 | 63,25 |

A hơn M0 1,23 điểm Macro-F1 và 1,38 điểm Accuracy. B hơn A 0,12 điểm
Macro-F1 và 0,07 điểm Accuracy. Phần cải thiện lớn hơn trong vòng này đến từ
việc train tiếp trên source; lợi ích bổ sung của CORAL còn nhỏ.

Với AU test đầy đủ, C thấp hơn A 0,15 điểm Macro-F1 và D thấp hơn B 0,06
điểm. CORAL tăng Macro-F1 0,21 điểm ở C → D, so với 0,12 điểm ở A → B.
Đây là quan sát trên một seed, chưa xác nhận tương tác AU–alignment ổn định.

Cả A và B chọn checkpoint tại step 700. Source-validation Macro-F1 tương ứng
là 77,32% và 76,72%. Loss training đều hữu hạn; CORAL của A bằng 0 đúng cấu
hình. CORAL thô trung bình của B là 0,006162, cũng bằng loss CORAL sau nhân
λ vì λ = 1.

## 3. Chuyển trạng thái dự đoán A → B

Hai model đổi dự đoán trên 811 ảnh. Có 275 ảnh sai → đúng và 254 ảnh
đúng → sai, tăng ròng 21 dự đoán đúng:

```text
ΔAccuracy = (275 − 254) / 30.370 = 0,069 điểm phần trăm
```

| Lớp thật | Sai → đúng | Đúng → sai | Chênh lệch số ảnh đúng |
|---|---:|---:|---:|
| Anger | 15 | 10 | +5 |
| Disgust | 10 | 8 | +2 |
| Fear | 1 | 2 | −1 |
| Happiness | 45 | 36 | +9 |
| Neutral | 147 | 149 | −2 |
| Sadness | 27 | 36 | −9 |
| Surprise | 30 | 13 | +17 |
| Tổng | 275 | 254 | +21 |

CORAL có tác động đến model nhưng đồng thời sửa đúng và tạo lỗi mới. Surprise
có mức tăng ròng lớn nhất; Sadness có mức giảm lớn nhất. Số ảnh đúng tăng
không thay thế việc đọc Macro-F1, vì Macro-F1 còn phụ thuộc precision/recall
của từng lớp.

## 4. Vì sao thêm AU giúp nhận ra nhiều ảnh Surprise hơn mà Macro-F1 vẫn giảm?

Trong 2.405 ảnh có nhãn Surprise (ngạc nhiên), A nhận ra đúng 1.215 ảnh,
còn C nhận ra 1.328 ảnh. Tỷ lệ nhận ra đúng trong số ảnh thật sự thuộc
lớp này (recall) tăng từ 50,52% lên 55,22%.

Nhưng C cũng gán nhãn Surprise cho nhiều ảnh thuộc lớp khác hơn. Chỉ riêng
ảnh Neutral (trung tính) bị đoán thành Surprise đã tăng từ 496 lên 697.
Vì vậy, trong số ảnh được dự đoán là Surprise, tỷ lệ đoán đúng (precision)
giảm từ 54,07% xuống 48,88%. F1 tính đến cả precision và recall, nên F1
của Surprise giảm nhẹ từ 52,24% xuống 51,85%.

Macro-F1 là trung bình F1 của bảy lớp, mỗi lớp có trọng số ngang nhau.
Ở Neutral, F1 giảm từ 66,47% xuống 64,54%. Mức tăng F1 ở các lớp khác
chưa đủ bù phần giảm chung, nên Macro-F1 của C thấp hơn A 0,15 điểm.

### Recall từng lớp trên ExpW (%)

| Lớp thật | Số ảnh | M0 | A | B | C | D | Số ảnh đúng tăng hoặc giảm từ C sang D |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anger | 1.319 | 51,48 | 46,32 | 46,70 | 45,56 | 46,47 | +12 |
| Disgust | 1.370 | 17,01 | 17,45 | 17,59 | 21,24 | 17,52 | −51 |
| Fear | 376 | 9,84 | 12,23 | 11,97 | 13,83 | 11,97 | −7 |
| Happiness | 9.941 | 87,15 | 86,71 | 86,80 | 85,47 | 86,95 | +147 |
| Neutral | 11.487 | 57,41 | 61,87 | 61,85 | 58,02 | 61,63 | +414 |
| Sadness | 3.472 | 41,53 | 43,46 | 43,20 | 44,61 | 43,61 | −35 |
| Surprise | 2.405 | 53,14 | 50,52 | 51,23 | 55,22 | 50,60 | −111 |

### Vì sao D đoán đúng nhiều ảnh hơn C nhưng recall trung bình lại giảm?

Neutral và Happiness chiếm hơn 70% tập test. D đoán đúng thêm 561 ảnh
ở hai lớp này và 12 ảnh Anger. Bốn lớp còn lại mất tổng cộng 204 ảnh đúng.
Tính trên toàn bộ tập test, D đúng thêm 369 ảnh, nên Accuracy tăng 1,22
điểm phần trăm. Khi tính trung bình recall với trọng số bằng nhau cho từng
lớp (balanced accuracy), kết quả lại giảm từ 46,28% xuống 45,54%.

Để đánh giá AU khi đã dùng CORAL, cần so D với B. Cả hai được chọn ở
bước 700. D nhận ra thêm 15 ảnh Happiness và 14 ảnh Sadness, nhưng mất
26 ảnh Neutral và 15 ảnh Surprise. Tính cả bảy lớp, D đúng ít hơn B
16 ảnh. Trong lần chạy này, thêm AU chưa cải thiện Macro-F1 khi dùng CORAL.

## 5. Phân tích dự đoán và embedding theo từng ảnh

Phần này đối chiếu `predictions.npz` theo ID trên cùng 30.370 ảnh ExpW test. Mỗi lần
so sánh, “sửa đúng” là ảnh bị model trước đoán sai và model sau đoán đúng.
“Làm sai” là chiều ngược lại. Số ảnh đổi dự đoán còn gồm cả những ảnh mà hai
model đều đoán sai nhưng chọn hai lớp khác nhau.

| So sánh | Sửa đúng | Làm sai | Đổi dự đoán | Tăng ròng ảnh đúng |
|---|---:|---:|---:|---:|
| A → B, thêm CORAL | 275 | 254 | 811 | +21 |
| A → C, thêm AU | 616 | 980 | 2.438 | −364 |
| B → D, thêm AU | 170 | 186 | 537 | −16 |
| C → D, thêm CORAL | 952 | 583 | 2.337 | +369 |

AU trong C đã sửa đúng 616 ảnh so với A, nhưng làm sai 980 ảnh vốn được A
phân loại đúng. Vì vậy Accuracy giảm 1,20 điểm phần trăm dù recall của
Disgust, Fear, Sadness và Surprise tăng. Happiness và Neutral chiếm phần lớn
tập test, nên những lỗi mới ở hai lớp này ảnh hưởng mạnh đến Accuracy. Khi
thêm CORAL vào C, D sửa đúng nhiều ảnh hơn số ảnh làm sai, nhưng so trực tiếp
với B thì D vẫn kém 16 ảnh đúng và 0,06 điểm Macro-F1.

### Hai heatmap chuyển trạng thái C → D

Trong hai bảng dưới, hàng là nhãn thật. Heatmap sửa đúng đặt ở cột lớp mà C
đã đoán sai. Heatmap làm sai đặt ở cột lớp mà D mới đoán sai. Mỗi ô ghi số
ảnh; đường chéo bằng không theo định nghĩa. Thứ tự cột là Anger (A), Disgust
(Dg), Fear (F), Happiness (H), Neutral (N), Sadness (Sd), Surprise (Sp).

**Heatmap sửa đúng, tổng 952 ảnh**

| Nhãn thật | A | Dg | F | H | N | Sd | Sp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anger | 0 | 15 | 4 | 2 | 0 | 0 | 6 |
| Disgust | 0 | 0 | 0 | 2 | 1 | 7 | 2 |
| Fear | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| Happiness | 21 | 51 | 6 | 0 | 68 | 15 | 34 |
| Neutral | 43 | **202** | 0 | 76 | 0 | 158 | 159 |
| Sadness | 4 | 20 | 6 | 13 | 17 | 0 | 6 |
| Surprise | 3 | 1 | 3 | 1 | 1 | 3 | 0 |

**Heatmap làm sai, tổng 583 ảnh**

| Nhãn thật | A | Dg | F | H | N | Sd | Sp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anger | 0 | 0 | 0 | 5 | 9 | 1 | 0 |
| Disgust | 5 | 0 | 0 | 15 | 34 | 8 | 1 |
| Fear | 4 | 0 | 0 | 3 | 0 | 0 | 2 |
| Happiness | 1 | 3 | 0 | 0 | 34 | 9 | 1 |
| Neutral | 5 | 6 | 0 | **166** | 0 | 35 | 12 |
| Sadness | 2 | 17 | 1 | 25 | 52 | 0 | 4 |
| Surprise | 21 | 1 | 5 | 43 | 47 | 6 | 0 |

C → D sửa 202 ảnh Neutral từng bị đoán là Disgust, 159 ảnh từng bị đoán
Surprise và 158 ảnh từng bị đoán Sadness. Ở chiều ngược lại, 166 ảnh Neutral
đang đúng bị D chuyển thành Happiness. Surprise mất 111 ảnh đúng khi so C với
D. Những con số này cho thấy cải thiện Accuracy không được chia đều cho các
lớp. Tỷ lệ cho từng ô có thể tính bằng số ảnh trong ô chia cho số ảnh của
chính hàng đó đủ điều kiện sửa đúng hoặc làm sai.

### Margin của cặp Happiness và Neutral

Chọn cặp có nhiều chuyển trạng thái sửa đúng và làm sai nhất trong C → D.
Happiness–Neutral có 344 ảnh, tiếp đến là Neutral–Sadness với 262 ảnh và
Disgust–Neutral với 243 ảnh. Đặt margin của một ảnh bằng logit Happiness trừ
logit Neutral. Margin dương nghĩa là trong hai lớp này model nghiêng về
Happiness. Khi chuyển từ C sang D, median thay đổi margin là −0,085 trên ảnh
Happiness và −0,257 trên ảnh Neutral. Trong các ảnh có nhãn thật thuộc hai
lớp, 528 ảnh đổi dấu margin.

Đổi dấu margin chỉ cho biết thứ tự giữa hai logit đã đảo. Nó không đảm bảo
prediction cuối cùng đổi theo, vì một trong năm lớp còn lại vẫn có thể có
logit cao hơn. Disgust–Neutral là cặp nên đọc thêm để hiểu việc D sửa nhiều
ảnh Neutral nhưng đồng thời làm giảm recall của Disgust.

### Embedding và giới hạn diễn giải

Evaluation lưu cả embedding g từ backbone và embedding z sau nhánh AU. Trên
ExpW test, median của tỷ lệ `||z−g|| / ||g||` là 0,140% ở C và 0,189% ở D.
Nhánh AU làm thay đổi embedding, nhưng độ thay đổi tương đối nhỏ theo phép đo
này. Nó chưa chứng minh model dùng đúng AU của từng ảnh. Cần so D với phép
xáo AU tại inference và với pooling đồng đều để kiểm tra điều đó.

Các so sánh dùng checkpoint đã chọn theo source validation. C được chọn tại
step 400, còn A, B và D tại step 700. Vì vậy khác biệt C → D còn chịu ảnh
hưởng của thời điểm checkpoint. Kết quả hiện chỉ có một seed và ExpW test đã
được dùng để khám phá lỗi. Chưa thể kết luận AU cải thiện adaptation ổn định
từ các số liệu này.

## Phụ lục. Dữ liệu dùng để đối chiếu

| Kết quả | Đường dẫn |
|---|---|
| M0 evaluation | `runs/au-coral/m0-evaluation/` |
| A training | `runs/au-coral/a-seed42-20261214-190606/` |
| A evaluation | `runs/au-coral/a-seed42-20261214-190606/evaluation/` |
| B training | `runs/au-coral/b-seed42-20261214-190747/` |
| B evaluation | `runs/au-coral/b-seed42-20261214-190747/evaluation/` |
| C evaluation với AU test đầy đủ | `runs/au-coral/c-seed42-20261215-010959/evaluation-complete-au/` |
| D evaluation với AU test đầy đủ | `runs/au-coral/d-seed42-20261215-011029/evaluation-complete-au/` |
| AU test cache | `runs/au_cache/hybrid/expw_test.csv` và `.json` |
| Paired analysis A → B | `runs/au-coral/a-to-b/` |

Mỗi evaluation có `metrics.json`, `predictions.npz` và resolved metadata.
Paired analysis có `comparison.json`, `corrected.png`, `harmed.png`,
`margin.png` và `margins.npz`. Hai heatmap báo số ảnh và tỷ lệ trong nhóm
đủ điều kiện của từng lớp thật. Margin hiện dùng cặp Sadness/Neutral;
hai head đều được update nên hình này chưa tách riêng tác động của embedding.
