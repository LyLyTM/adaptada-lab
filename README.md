# adaptada-lab

Phòng thí nghiệm số học chính xác cho **phân tích dữ liệu thích ứng
vượt rào cản riêng tư (adaptive data analysis)**: nhà phân tích nộp
mô hình tuần tự, mỗi mô hình chọn dựa trên điểm leaderboard đã công
bố, và câu hỏi là điểm công bố có còn bám rủi ro quần thể của mô
hình tốt nhất hay không. Thuật toán *cascade* chia mẫu thành
`O(log n)` khối, chỉ khối trên cùng cần chính xác, các khối còn lại
hấp thụ tính thích ứng qua kiểm tra chéo và hiệu chỉnh kernel
perceptron — đạt sai số gần cận dưới không thích ứng mà không cần
nhiễu differential privacy. Theo Florian E. Dorner & Moritz Hardt,
*Adaptive Data Analysis Beyond the Privacy Barrier*
([arXiv:2612.30694v1](https://arxiv.org/abs/2612.30694v1),
nộp 18/12/2026).

Toàn bộ chỉ dùng thư viện chuẩn Python. Analogue hữu hạn tự dựng:
miền `Z` gồm `d` loại với xác suất quần thể `Fraction`, mô hình là
vector loss hữu tỉ trên `Z`, mẫu biểu diễn bằng vector đếm theo khối
nên mọi cơ chế (leaderboard empirical ngây thơ, ladder Blum–Hardt,
cascade Algorithm 1) chạy số học hữu tỉ chính xác và phân phối trên
mẫu được liệt kê toàn bộ với trọng số đa thức. Float chỉ dùng cho
công thức λ của bài báo (logarit), cận đếm transcript (hàm mũ) và
Monte Carlo quy mô lớn hơn.

## Phạm vi đọc bài báo

Đã đọc abstract, Mục 1–6 toàn văn HTML (rào cản riêng tư, Định lý
2.1, cascade Algorithm 1 với kernel/hiệu chỉnh (1), lượng tử hoá
`Q` (2), Lemma 4.1 chứng chỉ kiểm tra đạt (3)–(4), cascade có trần
`C_i = ceil(C_0/4^i)` Mục 4.2, Mệnh đề 4.2–4.4, năng lượng và
mistake bound Lemma 5.1 (6), Lemma 5.2–5.3 tập trung, đếm transcript
Lemma 6.1 và hai cận hợp Mục 6.2). Chưa đọc Mục 7 (rút gọn truy vấn
thích ứng) và phụ lục chứng minh. Cài đặt nguyên văn Algorithm 1:
kiểm tra từ mức trên xuống, residual
`r_i = R̂_{i+1}(u) − R̂_i(u) − v_i(u)`, hiệu chỉnh kernel perceptron
`v_i += (λ/2)·s·K(·,u)`, ứng viên
`Q(R̂_{i+1}(u) + Σ_{j>i} v_j(u))` trên lưới `λ/8`, chỉ công bố khi
thắng điểm hiện tại ít nhất `λ`. Nhà phân tích tấn công là tự dựng:
probe tuần tự `u_j(z) = a_j + (1/2)·1[z≠j]` với offset giảm dần để
độ sụt điểm lộ tần suất mẫu từng loại, rồi nộp chỉ thị tập loại
thiếu đại diện; bản không thích ứng cố định tập cuối từ trước, bản
lặp nộp probe gần trùng để kích hoạt kiểm tra thất bại lặp lại.
λ trong analogue chính xác được quét tự do (1/16–1/4) vì công thức
λ của bài báo ở quy mô này nằm sâu trong vùng tầm thường (xem phát
hiện đầu tiên).

## Cài đặt và chạy

```bash
python3 -m unittest discover -s tests        # 25 test, ~5 giây
python3 benchmarks/bench_adaptada.py         # 15 bảng, ~3 phút
```

Không cần cài đặt; import trực tiếp `adaptada_lab.core`.

## Phát hiện chính (analogue chính xác trừ khi ghi khác)

- **Hằng số bài báo ở quy mô thiên văn**: với `k=1000, β=0,05`, công
  thức `λ = 21√(log(60knh/β)/b)` chỉ thoát vùng tầm thường
  `(h+1)λ ≥ 1/2` (thuật toán trả 1/2 mọi vòng) khi
  `n ≥ 19.716.571`; `k=10` cần `n ≥ 2.862.888`, `k=10^6` cần
  `n ≥ 127.934.172`. Cận Định lý 2.1 với hằng số `C=535` (Phụ lục D)
  vẫn trên 1/2 cho tới `n ≈ 10^10` và chỉ xuống 0,060 ở `n=10^12`.
  Tốc độ tiệm cận khớp cận dưới không thích ứng, nhưng điểm giao
  thực tế nằm ngoài mọi leaderboard thật.
- **Chia khối làm cascade thua ở quy mô nhỏ**: liệt kê chính xác
  `d=4, h=2, λ=1/8`, sai số leaderboard kỳ vọng của cascade là
  0,344 (`b=2`) và 0,274 (`b=3`), tệ hơn hẳn naive gộp toàn mẫu
  (0,221 / 0,176) và ladder (0,205 / 0,176): ứng viên dựa trên một
  khối `b` điểm nên nhiễu khối chi phối, trong khi naive/ladder
  dùng cả `(h+1)b` điểm. Tăng độ sâu `h=2→4` ở `b=2` không cứu
  được (0,344 → 0,345) dù tổng mẫu tăng; ladder cải thiện đều
  0,205 → 0,164. Cascade chỉ bắt đầu thắng naive trong Monte Carlo
  khi `n` đủ lớn và nhà phân tích đủ rộng (dưới đây).
- **Kernel là thành phần chịu lực thật, nhưng qua số hiệu chỉnh chứ
  không qua sai số**: với nhà phân tích lặp probe gần trùng, bỏ
  kernel làm số hiệu chỉnh kỳ vọng nổ từ 4,08 lên 12,94 (mỗi probe
  trùng kích hoạt lại cùng một bất đồng khối, đúng cảnh báo Mục
  1.2), trong khi sai số chỉ xấu đi 0,191 → 0,202. Ở nhà phân tích
  probe thường, bỏ kernel gần như không đổi sai số (0,274 → 0,279).
  Bỏ lượng tử hoá lưới `λ/8` còn *cải thiện* nhẹ sai số
  (0,274 → 0,271) — lưới chỉ phục vụ lập luận đếm, không phục vụ độ
  chính xác; bỏ biên công bố `λ` làm sai số xấu rõ (0,301).
- **Lemma 4.1 đúng tuyệt đối nhưng giả thiết hiếm khi holds ở quy
  mô nhỏ**: không một vi phạm nào trong liệt kê chính xác, song xác
  suất khối trên cùng chính xác trong `λ` trên mọi mô hình đã nộp
  chỉ là 0,000 (`λ=1/16`), 0,040 (`λ=1/8`), 0,777 (`λ=1/4`) tại
  `b=3`. Có điều kiện trên giả thiết đó, `E[lberr]` là 0,106 so cận
  `(h+1)λ = 0,375` tại `λ=1/8` — cận lỏng khoảng 3,5 lần.
- **Trần hiệu chỉnh bị chạm gần như chắc chắn ở quy mô nhỏ**:
  `P(chạm trần C_1=2) = 0,938` tại `b=3, λ=1/8` với
  `E[hiệu chỉnh mức 1] = 3,09`, trong khi Mệnh đề 4.2 hứa trần không
  bị chạm với xác suất cao — khoảng cách nằm ở hằng số λ: ở đây
  `bλ² = 0,047` thay vì lớn hơn `6ν+2` như chứng minh cần. Số lần
  đổi điểm công bố của cascade (2,65) còn nhiều hơn ladder (2,22)
  cùng λ.
- **Năng lượng Lemma 5.1 vượt ngưỡng rất xa**: tỉ số
  `E_i(U)/(cλ²/4)` trên mọi danh sách hiệu chỉnh trong liệt kê
  chính xác có min 3,11, trung vị 8,57, max 63,99 — mistake bound
  đúng nhưng lỏng gần một bậc độ lớn ở quy mô này, vì residual kích
  hoạt hiệu chỉnh thường lớn hơn λ nhiều lần. Ngược lại đuôi
  danh sách cố định `P(E ≥ cλ²/4)` tại `c=2, b=3` là 0,854
  (`λ=1/8`), 0,253 (`λ=1/4`), 0,008 (`λ=1/2`), còn cận Lemma 5.3
  bằng khoảng 54 — rỗng hoàn toàn cho tới khi `bλ² ≫ 144`.
- **Khối tham chiếu gần như luôn đại diện**: `P(G_U ⪰ Σ_U/2 thất
  bại và có hiệu chỉnh) = 0,0011` tại `b=3`, trong khi cận Lemma
  5.2 cho `c=2` là 1,73. Số hạng `+I` trong `G_U, Σ_U` làm điều
  kiện PSD dễ holds hơn nhiều so với phân tích ma trận Chernoff.
- **Đếm transcript lỏng thiên văn**: số transcript phân biệt thực
  tế trong liệt kê chính xác là 384, cận Lemma 6.1 ẩn cặp khối cho
  `5,8×10^33`, ẩn `{S_h}` cho 651. Lập luận mô tả độ dài đúng hướng
  nhưng thừa hàng chục bậc độ lớn ở mọi quy mô kiểm chứng được.
- **Monte Carlo: cascade thắng khi nhà phân tích rộng và n lớn**:
  `λ = 0,5/√b`, `d=16`: naive/ladder/cascade là
  0,065/0,045/0,051 tại `n=600`, 0,031/0,020/0,025 tại `n=2400`,
  0,016/0,016/0,014 tại `n=9600` — cascade vượt naive ở `n` lớn
  nhất nhưng vẫn thua ladder ở `n` trung bình, và đuôi p90 của
  cascade luôn nặng hơn ladder (0,067 so 0,048 tại `n=600`). Tại
  `n=2400`, tăng bề rộng nhà phân tích `d=8→32` làm sai số naive
  tăng 0,022 → 0,045 trong khi cascade chỉ 0,022 → 0,026 và ladder
  0,022 → 0,024: bảo vệ thích ứng phát huy đúng khi số truy vấn
  hiệu dụng lớn, nhưng ladder đơn giản vẫn cạnh tranh ngang ngửa ở
  mọi quy mô mô phỏng được. Số hiệu chỉnh cascade giữ quanh
  1,2–1,3 bất kể `n` khi `λ ∝ 1/√b`.

## English summary

Exact finite analogue of Dorner & Hardt's cascade for adaptive data
analysis (arXiv:2612.30694v1): rational loss vectors over a finite
type domain, per-block count samples, exact enumeration of the naive
leaderboard, Blum–Hardt ladder and Algorithm 1 cascade under a
probe-and-exploit adaptive analyst. Headline findings: the paper's
lambda formula stays in the trivial regime until n ≈ 2×10^7
(k = 1000) and the Theorem 2.1 bound with C = 535 exceeds 1/2 until
n ≈ 10^10; at exactly enumerable scales block fragmentation makes
the cascade worse than pooling (expected leaderboard error 0.274 vs
0.176 naive at b = 3, lambda = 1/8); the kernel correction is load-
bearing for correction counts under near-duplicate probes (4.08 vs
12.94 without) but barely moves error; Lemma 4.1 holds with zero
violations while its top-block hypothesis holds with probability
only 0.040 at lambda = 1/8; correction caps are hit with probability
0.938 at small scale; the Lemma 5.1 energy ratio has median 8.57;
transcript counting bounds overshoot the exact count 384 by tens of
orders of magnitude; in Monte Carlo the cascade overtakes the naive
leaderboard only at large n and wide analysts, while the plain
ladder stays competitive at every simulated scale.
