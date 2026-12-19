# Task 8.3. Class-conditional source AU prototype alignment

## 1. Mục tiêu

Thêm một AU alignment loss dùng prototype có điều kiện theo expression class.
Mỗi cặp `(class, AU)` có một source prototype được tính từ toàn bộ RAF-DB
train có nhãn thật. Trong adaptation, AU region feature của từng ảnh target
được kéo về source prototype ứng với pseudo-label của ảnh đó.

Task này thay target batch centroid bằng phép căn chỉnh theo từng ảnh. Source
prototype là reference cố định giữa hai lần refresh và không nhận gradient từ
target loss. Loss chỉ dùng target sample có pseudo-label tin cậy và chỉ dùng
prototype có đủ effective sample size.

Task giữ nguyên AU region pooling, AU intensity, spatial validity, `q_c`, POST
losses, pseudo-label policy và STR hiện có. Batch-centroid alignment của Task
8.1 vẫn được giữ để làm baseline. Không dùng ảnh ExpW do STR thêm vào source
loader để xây source prototype.

## 2. Phạm vi dữ liệu và thời điểm refresh

### 2.1 Tập dùng để xây prototype

Source prototype chỉ dùng các ảnh usable thuộc split train của RAF-DB manifest
gốc. Mỗi ảnh được đọc đúng một lần trong một lần refresh:

- không dùng `WeightedRandomSampler`;
- không sampling có hoàn lại;
- không `drop_last`;
- không trộn các ảnh ExpW do STR tạo ra;
- không dùng random horizontal flip khi refresh.

Cần một source-prototype loader riêng, có AU cache và spatial mask giống
training loader nhưng dùng transform xác định. Loader phải trả ảnh, source
label và AU metadata. Thứ tự dữ liệu có thể cố định theo manifest; công thức
không được phụ thuộc thứ tự batch.

### 2.2 Model state dùng để trích feature

Prototype dùng source native Stage 4 tokens của model adaptation tại thời điểm
refresh. Việc trích feature chạy trong `eval()` và `torch.no_grad()`, sau đó
khôi phục training state trước đó. Region pooling chạy bằng FP32.

Refresh diễn ra:

1. ở epoch 0, trước optimizer step đầu tiên;
2. sau các epoch mà target supervision được refresh, theo cùng lịch hiện có;
3. trước khi checkpoint của epoch boundary được ghi.

Ở mỗi mốc refresh, tạo target supervision trước rồi tạo source AU prototype từ
cùng model state. Checkpoint phải lưu cả hai snapshot cùng epoch và global step.
Thứ tự này giữ pseudo-label làm nhãn điều kiện cho loss trong epoch kế tiếp.

Khi resume từ checkpoint đã hoàn tất boundary, dùng nguyên hai snapshot đã lưu
và tiếp tục ở epoch kế tiếp; không refresh lại tại boundary đó. Nếu checkpoint
ghi nhận boundary chưa hoàn tất, hoàn tất đúng phần việc còn thiếu theo trạng
thái STR đã lưu trước khi bắt đầu epoch tiếp theo. Theo lịch hiện tại, epoch
cuối không refresh target supervision, nên cũng không refresh prototype; giữ
snapshot gần nhất trong checkpoint cuối.

## 3. Source AU prototype bank

### 3.1 Region feature và image weight

Tái sử dụng region pooling của Task 8.1. Với source image `k`, AU `a` và
normalized native tokens `Z_s`:

```math
r_{s,k}^{a}=
\frac{\sum_i M_{s,k,i}^{a}Z_{s,k,i}}
{\sum_i M_{s,k,i}^{a}+\epsilon}.
```

`g_{s,k}^{a}` dùng đúng validity policy hiện có: AU cache hợp lệ, spatial
metadata hợp lệ và mask mass đạt `tau_mask`. Effective image weight là:

```math
w_{s,k}^{a}=p_{s,k}^{a}g_{s,k}^{a}.
```

AU intensity, mask và validity metadata đều được detach. Source labels phải là
nhãn thật từ RAF-DB manifest.

### 3.2 Tích lũy trên toàn bộ source train

Với class `c`, tích lũy ba đại lượng cho từng AU:

```math
A^{a,c}=\sum_{k:y_{s,k}=c}w_{s,k}^{a}r_{s,k}^{a},
```

```math
S^{a,c}=\sum_{k:y_{s,k}=c}w_{s,k}^{a},\qquad
Q^{a,c}=\sum_{k:y_{s,k}=c}(w_{s,k}^{a})^2.
```

Mean AU weight theo class-AU được tính trên toàn bộ ảnh usable của class `c`,
kể cả ảnh có weight bằng 0:

```math
\bar w_s^{a,c}=\frac{S^{a,c}}{N_s^c},
```

trong đó `N_s^c` là số ảnh usable của class `c` trong RAF-DB train.

Prototype và Kish effective sample size là:

```math
P_s^{a,c}=\frac{A^{a,c}}{S^{a,c}+\epsilon},
```

```math
N_{\mathrm{eff},s}^{a,c}=
\frac{(S^{a,c})^2}{Q^{a,c}+\epsilon}.
```

Prototype hợp lệ khi:

```math
V_s^{a,c}=
\mathbb 1[N_{\mathrm{eff},s}^{a,c}\ge n_{\mathrm{proto}}]
\mathbb 1[S^{a,c}>\epsilon_{\mathrm{weight}}].
```

Bank lưu:

- `prototypes:[7,12,768]`, FP32;
- `valid:[7,12]`, boolean;
- `n_eff:[7,12]`, FP32;
- `weight_sums:[7,12]`, FP32;
- epoch và model step của lần refresh.

`prototype_n_eff_min` phải hữu hạn và lớn hơn 0. Đây là ngưỡng riêng vì
`n_eff_min=8` hiện tại được calibration cho batch-centroid loss. Không dùng lại
ngưỡng đó nếu chưa kiểm tra coverage trên 84 cặp class-AU.

## 4. Target-to-source prototype loss

Với target image `k`, lấy pseudo-label `ŷ_k` và trusted mask `m_k` từ target
supervision snapshot hiện có. Region feature target dùng cùng công thức pooling
và validity policy như source.

Khoảng cách đến source prototype là:

```math
D_k^a=
\left\|r_{t,k}^{a}-\operatorname{sg}(P_s^{a,\hat y_k})\right\|_2^2.
```

Trọng số của từng cặp image-AU là:

```math
\omega_k^a=
q_a p_{t,k}^{a}g_{t,k}^{a}m_kV_s^{a,\hat y_k}.
```

`q_a`, AU metadata, trusted mask và prototype validity không nhận gradient.
Source prototype được stop-gradient. Gradient đi từ target region feature qua
target branch và `shared_trunk`; nó không đi qua source prototype bank hay
metadata đã detach.

Loss chưa nhân `eta`:

```math
\mathcal L_{\mathrm{AU,class}}=
\frac{
\sum_{k\in B_t}\sum_a\omega_k^aD_k^a
}{
\sum_{k\in B_t}\sum_a\omega_k^a+\epsilon
}.
```

Nếu tổng weight bằng 0, trả một scalar zero vẫn nối với target computation
graph để backward an toàn. Không index prototype bằng pseudo-label của sample
không trusted trước khi tạo safe label; pseudo-label ngoài range ở sample
trusted phải báo lỗi rõ.

Total loss là:

```math
\mathcal L_{\mathrm{total}}=
\mathcal L_{\mathrm{POST}}+
\eta_{\mathrm{class}}\mathcal L_{\mathrm{AU,class}}.
```

`eta_class` phải được calibration lại trên gradient scale của loss mới. Giá
trị `eta` của Task 8.1 không được dùng làm mặc định đã xác nhận.

## 5. Tích hợp code và cấu hình

### 5.1 Module và interface

Tách region pooling thành helper dùng chung cho batch-centroid loss, prototype
refresh và class-conditional loss. Việc tách không được thay đổi kết quả số học
của Task 8.1.

Thêm một state owner riêng cho source AU prototype bank. Bank là training state
không trainable, không được đưa vào optimizer. `AdaptationTrainer` nhận thêm
source-prototype loader và gọi refresh theo lịch ở mục 2.2.

Giữ `au_alignment.mode: normal | shuffled` cho phép control intensity hiện có.
Thêm trường chọn objective để không đổi nghĩa các config cũ:

```yaml
au_alignment:
  objective: batch_centroid  # batch_centroid | source_class_prototype
  prototype_n_eff_min: null
  eta_class: null
```

Config cũ thiếu `objective` được hiểu là `batch_centroid`. Khi chọn
`source_class_prototype`, validation yêu cầu `prototype_n_eff_min` và
`eta_class` hữu hạn, không âm. `tau_mask`, `q_c`, `epsilon` và
`epsilon_weight` tiếp tục dùng config hiện có.

Vòng triển khai đầu chỉ hỗ trợ `mode: normal` cho objective mới. Nếu cần
shuffled control, phải định nghĩa rõ vector nào được hoán vị và thêm test riêng
trước khi bật.

### 5.2 Checkpoint và resume

Tăng checkpoint schema version. Checkpoint phải lưu toàn bộ bank state ở mục
3.2 cùng identity của original source manifest, AU cache và spatial cache dùng
để refresh.

Resume phải từ chối:

- prototype tensor, validity hoặc statistics sai shape;
- config objective, threshold hoặc `eta_class` khác;
- source manifest/cache identity khác;
- prototype snapshot có epoch hoặc global step không nhất quán với checkpoint.

Checkpoint cũ không có class-conditional bank chỉ được load khi objective là
`batch_centroid`. Không âm thầm khởi tạo lại bank khi resume objective mới.

## 6. Logging và calibration

Mỗi lần refresh ghi:

- số ảnh source đã quan sát và số sample ID duy nhất;
- số prototype hợp lệ trên 84 cặp;
- `N_eff` và weight sum theo class-AU;
- mean AU weight theo class-AU, tính cả mẫu có weight bằng 0;
- số class không có prototype hợp lệ cho từng AU;
- epoch, global step và thời gian refresh.

Mỗi epoch training ghi:

- `loss_au_class` và `eta_class * loss_au_class`;
- trusted target count;
- tổng effective weight của loss;
- số cặp image-AU đóng góp;
- tỷ lệ target sample có ít nhất một prototype hợp lệ;
- mean distance và loss contribution theo AU, theo class khi có support;
- loss numerator và tỷ trọng numerator đóng góp theo pseudo-label class;
- non-finite count.

Với pseudo-label class `c`, đặt `U_c=Σ_{k:ŷ_k=c}Σ_a ω_k^a D_k^a` và
`U=Σ_c U_c`. Log `U_c/(U+ε)` làm tỷ trọng đóng góp theo class và
`U_c/(Σ_{k,a}ω_k^a+ε)` làm phần loss tuyệt đối của class trong scalar loss.
Khi `U=0`, tỷ trọng đóng góp theo class bằng 0.

Calibration gồm hai bước. Trước hết, báo coverage của 84 prototype trên một
danh sách `prototype_n_eff_min` cố định. Sau đó đo gradient của POST và loss
mới trên cùng encoder parameters và cùng các target batch cố định để chọn
`eta_class`. Không dùng ExpW validation hoặc test accuracy để chọn threshold
hay `eta_class`.

## 7. Test scenarios

### Scenario 1: Tích lũy prototype đúng công thức

Dùng fixture nhỏ có hai class, nhiều AU và feature tính tay được. Kiểm tra
label routing, weighted sum, weight sum, squared-weight sum, prototype và
`N_eff`. Chia cùng dữ liệu thành các batch khác nhau hoặc đảo thứ tự batch phải
cho cùng kết quả trong sai số số học.

### Scenario 2: Tương đương source-only và paired native features

Dùng cùng tensor ảnh source, đặt model ở `eval()` để dropout và stochastic
depth tắt. So sánh `source_native_tokens` từ paired forward với native tokens
từ source-only forward. Hai tensor và region features tương ứng phải khớp
trong sai số số học. Không yêu cầu so sánh này trong `train()` mode.

### Scenario 3: Duyệt toàn bộ original source train

Loader fixture có số mẫu không chia hết cho batch size. Mỗi source sample ID
phải xuất hiện đúng một lần; batch cuối không bị bỏ. Sampling cân bằng và STR
samples không được đi vào prototype bank. Refresh dùng transform xác định và
khôi phục model training state sau khi hoàn thành.

### Scenario 4: Validity và zero evidence

Kiểm tra cặp class-AU bị loại khi `N_eff < prototype_n_eff_min`, weight sum quá
nhỏ, AU invalid hoặc spatial mask invalid. Khi cả 84 prototype không hợp lệ,
loss finite, bằng 0 và backward an toàn.

### Scenario 5: Pseudo-label, trusted mask và gradient

Target sample phải chọn đúng prototype theo pseudo-label. Sample không trusted,
target AU invalid và prototype invalid có weight bằng 0. Backward tạo gradient
cho target tokens/model parameters nhưng không tạo gradient cho prototype,
`q_c`, intensity hoặc mask.

### Scenario 6: Loss normalization

So sánh loss với phép tính tay trên vài image-AU. Nhân toàn bộ valid weight với
cùng một hằng số phải giữ nguyên loss. `q_c` phải được áp dụng đúng một lần và
`eta_class` chỉ nhân đúng một lần trong total loss.

### Scenario 7: Refresh, checkpoint và resume

Chạy fixture qua epoch 0 và một refresh boundary. Kiểm tra bank thay đổi theo
model state mới, checkpoint lưu đúng snapshot và resume không refresh lặp.
Resume phải từ chối config, cache identity và bank shape không khớp.

### Scenario 8: Baseline compatibility

`objective: batch_centroid` phải giữ kết quả và checkpoint contract của Task
8.1 trong sai số số học. Objective mới với `eta_class=0` phải khớp total POST
loss của cùng AU attention mode. Target-only evaluation không phụ thuộc source
AU prototype bank.

## 8. Tiêu chí hoàn thành

Task hoàn thành khi:

1. Source prototype bank có shape `[7,12,768]` và được tính từ mỗi ảnh usable
   của original RAF-DB train đúng một lần tại mỗi refresh; source-only và
   paired native features khớp trong `eval()` mode.
2. Prototype validity dùng Kish effective sample size theo từng class-AU; cặp
   không đủ support không tham gia loss; `prototype_n_eff_min` hữu hạn và lớn
   hơn 0.
3. Target loss dùng đúng pseudo-label, trusted mask, AU intensity, spatial
   validity, `q_c` và prototype validity theo công thức ở mục 4.
4. Gradient chỉ đi qua target region feature; bank và toàn bộ weight metadata
   được detach; gradient qua `shared_trunk` được kiểm tra.
5. Refresh, checkpoint và resume giữ một snapshot nhất quán; mismatch về
   config hoặc dữ liệu bị từ chối rõ ràng.
6. Tám test scenarios đạt. Batch-centroid baseline và target-only evaluation
   không bị thay đổi.
7. `prototype_n_eff_min` và `eta_class` có báo cáo calibration riêng trước khi
   chạy full adaptation.

Full training và so sánh accuracy thuộc task thí nghiệm tiếp theo. Tối thiểu
cần so sánh POST baseline, batch-centroid alignment và class-conditional source
prototype alignment dưới cùng source checkpoint, seed, AU attention mode và
protocol chọn checkpoint.

