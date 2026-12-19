# Baseline CD-FER: RAF-DB → ExpW với AU và CORAL

Minh và Đức dùng tài liệu này để dựng bản đầu. Ý tưởng là giữ nguyên đường dự đoán của model RAF-DB, thêm một đường đọc vùng mặt theo AU, rồi align đúng embedding mà classifier dùng. Khi thay một module ở các vòng sau, mình vẫn so được với cùng một baseline.

## 1. Mục tiêu và protocol

- Source initialization: `runs/source-pretraining-val/best.pt`, Swin-T và source prototype head từ cùng checkpoint. Head thực tế là `g @ source_prototypes.T`, không thay bằng classifier mới.
- Target: manifest ExpW hiện tại, evaluation gồm **30.370 ảnh test**. Ghi SHA-256 của manifest và checkpoint vào từng run; số ảnh đúng chưa đủ để xác nhận cùng split.
- AU: **hybrid Py-Feat/OpenGraphAU**, 12 kênh `(1,2,4,5,6,9,12,15,17,20,25,26)`. Kế thừa mapping detector và source scaling đã lưu, không chọn lại bằng ExpW. Xem [hybrid AU](hybrid_au_guided_adaptation.md).
- Chạy **một seed 42**. Kết quả là thăm dò; chưa kết luận độ ổn định qua seed. Target thứ hai nằm ngoài phạm vi vòng này.
- Metric chính: **Macro-F1 trên ExpW**. Vẫn báo Accuracy, balanced accuracy và precision/recall/F1 từng lớp. Accuracy tăng nhưng Macro-F1 giảm chưa đạt ưu tiên chính.
- A–D train đủ cùng số optimizer steps, không early stopping. Chọn checkpoint có **source-validation Macro-F1 cao nhất**; hòa điểm giữ checkpoint sớm hơn. Validation cùng lịch cho cả bốn run, luôn có ở bước cuối.
- Khôi phục source validation bằng `validation_ratio` và `seed` trong checkpoint gốc; loại các ID này khỏi training A–D. Manifest source phải tương ứng với dữ liệu pretraining; checkpoint cũ chưa có fingerprint manifest nên cần đối chiếu provenance trước chạy chính.
- Không dùng nhãn ExpW validation/test để chọn checkpoint, lambda, detector hoặc threshold. Quy tắc chọn checkpoint theo ExpW validation của POST cũ không áp dụng ở đây.
- M0/A/B trước, đọc tác động CORAL rồi C/D và các ablation. Không mang BCS, pseudo-label, STR, adversarial loss hay AU-centroid alignment từ POST sang vòng này.

Số bước, batch size, learning rate, λ và lịch validation cần chốt trước khi so sánh A–D. Pilot chỉ dùng source và target không nhãn để kiểm tra logits ban đầu, gradient, thang loss và mức thay đổi embedding. Nếu source-only cũ không cùng manifest và preprocessing, xuất lại M0.

## 2. Dữ liệu vào, đầu ra và quy ước

| Thành phần | Dữ liệu | Dùng vào việc gì |
|---|---|---|
| Source train | Ảnh RAF-DB, nhãn biểu cảm, ID ảnh | Học phân loại và ước lượng covariance của source |
| Target adaptation | Ảnh ExpW, ID ảnh | Ước lượng covariance của target |
| Source validation | Split RAF-DB giữ riêng | Kiểm tra checkpoint gốc, theo dõi source classification |
| Target evaluation | Split ExpW giữ riêng, nhãn chỉ mở khi đánh giá | Tính metric và phân tích chuyển biên |

Chốt danh sách ID từng split, mapping tên lớp và thứ tự logits trước khi chạy. Giữ cách crop, resize, normalize và cách pooling của checkpoint RAF-DB. Khi inference, đầu vào là một ảnh mặt; đầu ra là logits và nhãn biểu cảm. Một ảnh target đi qua model độc lập.

## 3. Pipeline trong một lần forward

```text
Ảnh mặt x
  ├─ Image encoder RAF-DB ── spatial tokens V ──────────┐
  │                       └─ global embedding g ───┐    │
  └─ AU detector frozen ──── điểm AU p             │    │
                                                  │    │
K learned AU queries E ── cross-attention đọc V ◄─┼────┘
                         │                        │
                         ▼                        │
                K vector vùng mặt R               │
                         │                        │
                  pool theo p → u                 │
                         │                        │
                         └── W_o(u) + g ◄─────────┘
                                      │
                                      z → head RAF-DB → logits

Train: CE(logits_source, nhãn_source) + λ · CORAL(z_source, z_target)
```

Attention chạy giữa AU query và visual tokens **của cùng ảnh**. Source và target gặp nhau ở CORAL, sau fusion. Nhánh AU trong v0 dùng danh tính AU học được và điểm detector; không cần text encoder.

| Tensor | Shape | Lấy ở đâu |
|---|---|---|
| V | B × N × C | N vị trí không gian của feature map, C channel |
| g | B × d | Vector mà head của checkpoint gốc nhận |
| p | B × K | K điểm AU không âm, cùng thứ tự kênh ở cả hai miền |
| E | K × h | Một query học được cho mỗi AU, dùng chung giữa các ảnh |
| A | B × K × N | Attention map, một hàng trên N vị trí cho từng AU |
| R | B × K × h | Một vector thị giác cho từng query |
| u, z | B × h, B × d | Feature gộp theo AU và feature sau fusion |
| logits | B × L | L lớp biểu cảm chung theo thứ tự head RAF-DB |

## 4. Các module

### Image encoder

Load cả encoder và expression head từ cùng checkpoint. Với CNN, lấy feature map cuối trước pooling, flatten hai chiều không gian thành V. Với ViT, lấy patch tokens cho V và giữ đường CLS hoặc pooling nguyên gốc cho g. Ví dụ feature map 7 × 7 × 512 cho 49 tokens, mỗi token có 512 chiều. Nếu đưa duy nhất một pooled token vào attention, mỗi AU chỉ có một vị trí để chọn.

### AU detector và cache

Chạy một detector cố định cho cả hai domain. Dùng cùng face crop, sau đó áp preprocessing riêng của từng model. Cache theo ID, lưu tên detector, phiên bản, thứ tự AU, scale điểm và valid mask. Nếu ảnh không detect được, đặt các trọng số AU bằng 0 và giữ ảnh trong batch. Báo tỷ lệ detect lỗi theo domain. Nếu flip ảnh mà có kênh AU trái/phải, đổi kênh tương ứng hoặc tắt flip cho pilot.

E và p có hai vai trò khác nhau. E cho model biết query nào đang đọc ảnh. p cho model biết mức hoạt động detector quan sát được ở ảnh cụ thể. Trong v0, p chỉ tham gia pooling; dùng cùng một ảnh với p khác phải giữ nguyên attention map và có thể thay đổi u.

### Cross-attention và AU pooling

Bắt đầu với một attention head. Ví dụ chọn h = 128; C và d lấy theo backbone thật. Ký hiệu Kv là key thị giác để tránh nhầm với số AU là K.

```python
# V: [B, N, C], E: [K, h]
Q = query_proj(E)                       # [K, h]
Kv = key_proj(V)                        # [B, N, h]
Vv = value_proj(V)                      # [B, N, h]
A = ((Q @ Kv.transpose(-1, -2)) / h**0.5).softmax(dim=-1)
R = A @ Vv                              # [B, K, h]
p = scores.float().masked_fill(~valid_mask, 0.0)
u = (R.float() * p[..., None]).sum(dim=1) / (p.sum(dim=1, keepdim=True) + 1e-6)
```

Ở đây mỗi query tạo một phân phối trên **vị trí**. Pooling sau đó tạo trung bình trên **các AU**. Kiểm tra hai trục này riêng. Khi toàn bộ p bằng 0 thì u bằng 0. Khi mọi điểm đều thấp nhưng khác 0, chuẩn hóa theo tổng vẫn có thể cho u lớn. Đây là failure cần theo dõi khi đọc kết quả.

### Residual fusion và classifier

```python
# Khởi tạo một lần: output_proj = Linear(h, d, bias=False), weight = 0.
z = g + output_proj(u)
logits = original_expression_head(z)
```

Giữ nguyên normalization hoặc dropout thuộc head cũ. Trước bước update đầu tiên, để cả model cũ và mới ở eval mode, đưa cùng batch qua hai model rồi kiểm tra logits khớp với sai số số học. Ở backward đầu tiên W_o có thể nhận gradient trong khi E chưa nhận gradient vì W_o đang bằng 0; kiểm tra lại gradient của attention sau khi W_o đã update.

## 5. Training step

Với Z có B hàng và d cột, center từng chiều rồi tính sample covariance. B của mỗi miền cần lớn hơn 1. Tính covariance ở FP32. Với hai miền, d phải bằng nhau.

```python
def covariance(z):
    z = z.float()
    centered = z - z.mean(dim=0, keepdim=True)
    return centered.T @ centered / (z.size(0) - 1)

def coral(zs, zt):
    diff = covariance(zs) - covariance(zt)
    return diff.square().mean() / 4      # mean() đã chia cho d²

for source_batch, target_batch in paired_batches:
    xs, ys, ps = source_batch            # ps, pt đã xử lý valid mask
    xt, pt = target_batch
    optimizer.zero_grad()
    logits_s, zs = model(xs, ps)
    _, zt = model(xt, pt)
    ce = cross_entropy(logits_s, ys)     # đưa logits vào CE
    alignment = coral(zs, zt)
    loss = ce + lambda_align * alignment
    loss.backward()
    optimizer.step()
```

Cho encoder, classifier, queries và các projection học ở run chính. Detector frozen. Dùng cùng số update, cách lấy batch, augmentation và lịch learning rate giữa các run. Có thể bắt đầu từ recipe fine-tune đã kiểm chứng trên RAF-DB. Với BatchNorm, chốt một chính sách cho cả bốn run; cách đơn giản là giữ cố định running statistics của checkpoint để target forward không tạo thêm một cơ chế adaptation ngoài CORAL.

Log CE, CORAL thô, λ × CORAL và gradient norm tại encoder trên vài batch đầu. Kiểm tra CORAL(Z, Z) gần 0 và hoán vị hàng của Z không làm đổi covariance. Giữ batch đủ lớn trong giới hạn máy, bỏ batch cuối nếu thiếu mẫu. Khóa λ, quy tắc chọn checkpoint và số bước trước so sánh chính. Accuracy target test chỉ dùng cho đánh giá.

## 6. Ma trận thực nghiệm

| Run | Embedding đưa vào head | Objective | Cần đọc |
|---|---|---|---|
| M0 | g | Checkpoint RAF-DB gốc | Target trước khi train tiếp |
| A | g | CE | Ảnh hưởng của việc train tiếp trên source |
| B | g | CE + CORAL(g_s, g_t) | Tác dụng của alignment image-only so với A |
| C | z | CE | Tác dụng của nhánh AU so với A |
| D | z | CE + CORAL(z_s, z_t) | Tác dụng của alignment khi có AU so với C |

Chạy M0/A/B trước. Đo covariance trên các batch đánh giá giữ cố định để tránh đọc nhầm dao động do thành phần batch. Sau khi hiểu B so với A, chạy C/D. Theo từng metric và seed ghép cặp, tính (D − C) − (B − A). Nếu D hơn B còn C hơn A một lượng tương tự, mình có bằng chứng AU giúp phân loại; tác dụng riêng của AU lên adaptation cần thêm bằng chứng.

**AU shuffle.** Xáo cả vector p giữa các ảnh hợp lệ trong cùng domain, ghi lại seed hoán vị và quy ước test. Với hybrid có validity từng kênh, chỉ hoán vị trong nhóm có cùng validity mask để giữ nguyên vị trí thiếu; nhóm nhỏ hơn hai ảnh không xáo. Báo số mẫu đủ điều kiện và số mẫu thực sự đổi vector, vì coverage thấp làm control yếu đi. Không dùng helper POST cũ xáo độc lập từng kênh. Train lại D với p xáo rồi test bằng p thật như D để so đóng góp của correspondence trong train. Một phép thử riêng là giữ nguyên model D đã train bằng p thật rồi đánh giá lại với p xáo để đo độ nhạy tại inference. Báo hai phép thử riêng.

**Attention ablation.** Thử g + projection(p) với cùng head và loss. Nếu kết quả sát D thì vector AU có thể đã đủ cho cấu hình này. Nếu learned pooling với p đồng đều cũng sát D, kiểm tra xem phần tăng chủ yếu đến từ việc có thêm một đường đọc spatial tokens hay không.

## 7. Đọc embedding và kiểm chứng alignment

1. **Lưu theo ID.** Với cùng tập target, lưu logits và dự đoán ở M0/A/B/C/D. Với checkpoint dùng để chẩn đoán, lưu thêm g, z, p, valid mask. Giữ một tập con cố định để xuất attention map.
2. **Đếm sửa đúng và làm sai.** Với hai model trên cùng N ảnh, Δaccuracy = (số sai → đúng − số đúng → sai) / N. So A với B và C với D, đồng thời tính thay đổi so với M0. Báo macro-F1 là metric chính, accuracy, recall và số mẫu mỗi lớp. Vòng này chỉ seed 42; nhiều seed là bước kiểm chứng về sau.
3. **Vẽ hai heatmap.** Hình lỗi mới dùng hàng là lớp thật, cột là lớp mới dự đoán sai. Hình sửa đúng dùng hàng là lớp thật, cột là lớp cũ từng bị đoán sai. Kèm số đếm và tỷ lệ trên nhóm đủ điều kiện của lớp đó; để trống ô tỷ lệ khi mẫu số bằng 0.
4. **Đo margin.** Với cặp a/b, dùng m = logit(a) − logit(b). Với head tuyến tính cố định, Δm = (w_a − w_b)ᵀΔz cho cùng một ảnh. Khi so trực tiếp hai checkpoint bằng công thức này, cả hai phải dùng đúng cùng head. Chạy một cặp đối chứng với head frozen để tách tác động của chuyển dịch embedding; lặp lại setting train bình thường để kiểm tra tác động lên task. Đổi dấu margin chỉ đổi thứ tự của hai lớp; kiểm tra cả top-1 trong toàn bộ L lớp.
5. **Xem ảnh và attention.** Chọn theo cùng quy tắc ba nhóm: được sửa, bị làm sai, giữ đúng. Đặt ảnh gốc, AU scores, map trên cùng crop, logits và nhãn thật cạnh nhau. Khi so ảnh qua checkpoint, giữ cùng thang màu và ghi rõ AU nào đang xem. Nếu dùng t-SNE/UMAP để minh họa, dùng cùng tập ảnh và một hệ tọa độ chung; dựa vào margin và chuyển trạng thái trên embedding gốc để rút kết luận.

ExpW đã được dùng để tìm failure nên được ghi nhận là tập khám phá. Target thứ hai nằm ngoài phạm vi baseline hiện tại; nếu mở rộng sau này, khóa thiết kế trước khi kiểm chứng. Không đưa nhãn expression target vào loss, điều chỉnh threshold hoặc chọn checkpoint bằng target evaluation.

## 8. Chọn bước tiếp theo từ kết quả

| Quan sát | Thử gì tiếp | Bằng chứng cần có |
|---|---|---|
| p thật gần p xáo, nhiều query nhìn cùng một vùng | Giữ fusion và CORAL, thay cơ chế conditioning của query | p đúng tạo lợi ích vượt xáo; hiệu quả lặp lại qua seed |
| Nhánh AU làm hại chủ yếu ở ảnh nghiêng hoặc detector yếu | Thống kê norm của W_o(u) theo độ tin cậy rồi thử gate ở fusion | Giảm số lỗi mới ở nhóm yếu, giữ lợi ích ở nhóm đáng tin |
| Covariance giảm nhưng phát sinh lỗi tập trung ở một cặp lớp | So margin và nhóm đối chứng cùng margin ban đầu; đọc margin-aware hoặc class-conditional alignment | Thay objective giữ được số ảnh sửa đúng và giảm số ảnh bị lật sai |
| Chỉ thấy cải thiện representation, chưa thấy tương tác với CORAL | Giữ kết luận ở mức feature learning rồi kiểm tra target thứ hai | Tách được tác động AU và tác động adaptation |

Trước khi sửa module, ghi một giả thuyết cụ thể, phương pháp gần nhất đã xử lý phần nào và kết quả nào sẽ khiến mình bỏ giả thuyết. Bản triển khai v0 là điểm đối chứng cho quá trình đó.

## 9. Tiêu chí nghiệm thu

- M0 giữ nguyên đường dự đoán của checkpoint RAF-DB. Trước update đầu tiên, logits của model có nhánh AU khớp model gốc trong sai số số học.
- A–D dùng cùng split, checkpoint khởi tạo, số bước train, augmentation và chính sách BatchNorm. Source validation không tham gia training; nhãn ExpW không tham gia loss hay chọn checkpoint.
- Báo Macro-F1, Accuracy và metric từng lớp trên cùng tập ExpW test. Lưu logits, embedding, AU và dự đoán theo ID để so A → B và C → D, gồm số ảnh sửa đúng và làm sai.
- Báo riêng kết quả train D bằng AU xáo và kết quả xáo AU khi inference trên D đã train bằng AU thật. Phân biệt kết quả của pooling đồng đều và fusion trực tiếp từ vector AU nếu chạy các ablation này.
- Kết luận về tác dụng AU đối với adaptation dựa trên `D − C` so với `B − A`; một seed chỉ cho kết quả thăm dò.

## Tài liệu liên quan

Kết quả thực nghiệm: [AU–CORAL ablation trên ExpW](../experiments/au_coral_ablation.md).

[Deep CORAL](https://arxiv.org/abs/1607.01719) · [MetaAlign](https://openaccess.thecvf.com/content/CVPR2021/papers/Wei_MetaAlign_Coordinating_Domain_Alignment_and_Classification_for_Unsupervised_Domain_Adaptation_CVPR_2021_paper.pdf) · [DMSRL](https://ieeexplore.ieee.org/abstract/document/9676449) · [OSA](https://doi.org/10.1016/j.ins.2026.123584) · [AdaFER](https://www.mdpi.com/2076-3417/12/9/4366) · [POST](https://doi.org/10.1002/cav.2260).
