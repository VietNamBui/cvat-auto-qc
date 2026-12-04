# CVAT Auto QC — bối cảnh project

Hệ thống **2D Auto QC cho CVAT**, phục vụ dữ liệu DMS (Driver Monitoring System) và OMS (Occupant Monitoring System). **Trước mắt tập trung DMS Facial Landmarks.** Mục tiêu: tự động phát hiện annotation có dấu hiệu sai, chỉ ra **frame, bộ phận, landmark, rule bị vi phạm và bằng chứng (số đo)** để reviewer kiểm tra. Ưu tiên kết quả **giải thích được**.

- Thời gian: khoảng 3 tuần (bắt đầu 05/11/2026).
- Không dùng guideline và dataset nội bộ chưa được phép. Dùng **dữ liệu công khai hoặc tự quay**; bộ luật do người tự tổng hợp và viết tay.
- Ngôn ngữ trao đổi: tiếng Việt. Code, tên biến, comment trong code: tiếng Anh.

Tài liệu này tách rõ ba loại thông tin, đừng lẫn với nhau:
- **[Hiện có]** — đã có trong code (đối chiếu repository ngày 15/11/2026).
- **[Mục tiêu]** — thiết kế đã thống nhất, code chưa theo kịp.
- **[Chưa làm]** / **[Tạm hoãn]** — chưa triển khai, hoặc cố ý chưa triển khai.

## Ràng buộc về thuật toán và bảo mật (bắt buộc)

- **Không dùng AI/ML model để QC**, kể cả model pretrained. Không gọi OpenAI, Claude, Gemini hay Cloud Vision API để phân tích dữ liệu QC. Không dùng LLM ở bất kỳ bước nào của QC. Claude Code chỉ hỗ trợ viết phần mềm.
- **Được dùng** thuật toán hình học, thống kê, xử lý ảnh truyền thống, phân tích chuyển động.
- **Được dùng OpenCV, NumPy, SciPy** khi cần. OpenCV chỉ cho xử lý truyền thống: grayscale, CLAHE, Canny, contour, Lucas–Kanade optical flow, geometric transformation. **Không dùng OpenCV DNN** hay bất kỳ module chạy deep learning model nào.
- **QC chạy local / on-premises.** Không thiết kế chức năng gửi ảnh, annotation hay dữ liệu ra dịch vụ bên ngoài. Khi triển khai thật phải rà dependency, logging và lưu lượng mạng để dữ liệu không rời môi trường được phép.
- [Hiện có] Code QC hiện viết bằng Python thuần (chưa có OpenCV/NumPy/SciPy trong `requirements.txt`, chưa đọc pixel). Đây là trạng thái code, **không phải ràng buộc**: được thêm các thư viện trên khi rule cần.

## Những quyết định đã chốt (không làm ngược lại)

- **Mọi rule ngang hàng.** Không base rule / project rule, không `extends`, `overrides`, `layer`. Rule chỉ phân loại theo category (`domain`, `area`, `error_type`).
- **Không có tính năng đọc guideline để sinh rule** (không tách câu, không LLM soạn nháp, không bảng duyệt luật). Rule do người viết tay.
- **Thư mục phẳng.** Mọi rule nằm thẳng trong `qc/rules/`, mọi thuật toán nằm thẳng trong `qc/algorithms/`. Không chia thư mục con.
- **OOP: mỗi file một class.** Thuật toán là mixin (tương đương trait của PHP); rule là class kế thừa `Rule` + mixin (hoặc chỉ `Rule` nếu là phép kiểm dữ liệu).
- **Thư viện thuật toán: 12 kỹ thuật, 4 nhóm A–D** (ban đầu 14; ngày 15/11/2026 bỏ Temporal Difference và Optical Flow vì chưa rule nào dùng — thêm lại khi làm rule thời gian / ảnh). Không phải giới hạn cứng. Ưu tiên tái sử dụng cái đã có, không viết trùng.
- **Thuật toán chỉ đo, rule quyết định.** Thuật toán trả về số đo / kết quả hình học; rule áp schema, ngoại lệ, ngưỡng rồi báo lỗi.
- **Không có chế độ shadow / draft / deprecated** cho rule.
- **QC do người bấm chạy**, không tự chạy khi job đổi trạng thái. Nút "Chạy QC" **chỉ hiện ở trang danh sách Jobs** (`/jobs`), mở popup liệt kê job; tích chọn rồi bấm "Tiến hành QC Auto" thì popup tự đóng, card job hiện vòng xoay "QC running" và một thông báo nhỏ theo dõi tới khi xong (có nút tải lại trang). Ngoài ra (người dùng yêu cầu 03/12/2026, cho demo) màn hình gán nhãn của job có nút **"QC job này"** trên thanh công cụ trên cùng: bấm Save của CVAT, chạy QC job đang mở, hiện popup giữa màn hình "Đã QC xong, đang tải lại trang…" (vòng xoay) rồi tự tải lại trang để thấy Issue mới. Webhook + watcher vẫn còn trong code nhưng mặc định tắt; chỉ bật bằng `QC_AUTO_RUN=true` khi người dùng yêu cầu.
- **Ngưỡng phải hiệu chỉnh từ dữ liệu** (dữ liệu đã kiểm tra + trường hợp cố ý gán sai, ví dụ phân vị). Không tự đặt ngưỡng tùy ý rồi coi là chuẩn.

## Bản chất bài toán

QC 2D = chỉ ra **frame nào sai, sai ở đâu (đối tượng, landmark), sai luật gì, bằng chứng gì, chắc chắn đến mức nào**. Khác QC gốc của CVAT (so với Ground Truth trên mẫu 5–15%): QC này so với **bộ luật**, trên **100% frame**.

### [Mục tiêu] Ba khả năng kiểm tra dùng chung

Mỗi rule chỉ dùng phương pháp nó cần, **không bắt buộc đủ cả ba**. Thuật toán và feature phải dùng lại giữa các rule.

**A. Single-frame geometry** — trên một frame: tọa độ landmark, khoảng cách, thứ tự, góc, hình dạng, đường nối, quan hệ vị trí giữa các bộ phận, tỷ lệ kích thước. [Hiện có: các rule hiện tại đều thuộc loại này.]

**B. Multi-frame temporal** — cùng landmark / bộ phận qua các frame: điểm di chuyển bất thường, hình dạng đổi đột ngột, so với frame trước/sau, trạng thái occlusion, skeleton biến mất, track ID không nhất quán.
- Dùng median, thống kê bất thường, chuẩn hóa kích thước để giảm báo nhầm.
- **Không lấy trung bình toàn video một cách máy móc**: chọn các frame gần nhau về thời gian; trạng thái mắt có thể đổi rất nhanh khi chớp mắt.
- [Hiện có: `object_matching`, `geometric_registration`, `statistical_outlier` đã code; adapter đã nội suy track; DMS-003…005, 010, 011, 015, 016 so với frame lân cận cùng người. Chưa có rule theo dõi chuyển động / track (DMS-020…024); `temporal_difference` đã bỏ khỏi thư viện (15/11/2026), viết lại khi cần.]

**C. Pixel-based image analysis** — dùng OpenCV đọc ảnh gốc từ CVAT, xử lý trên máy/server nội bộ: cắt ROI, tăng tương phản (CLAHE), đường biên / contour (Canny), optical flow (Lucas–Kanade), đối chiếu đặc điểm ảnh với annotation. Xử lý ảnh truyền thống, không AI model.
- [Chưa làm: adapter chưa tải ảnh frame; chưa cài OpenCV; chưa có thuật toán optical flow (đã bỏ mô tả khỏi thư viện 15/11/2026).]

### [Mục tiêu] Kiến trúc logic

```
CVAT data → Data normalization → Algorithm library → Feature extraction → QC rule engine → QC result
```

Đối chiếu với code hiện tại:
- Data normalization = `qc/adapter.py` → `JobData` / `Shape` / `Point` (`qc/model.py`). [Hiện có, chỉ annotation; chưa có ảnh.]
- Algorithm library = `qc/algorithms/` (mixin). [Hiện có.]
- Feature extraction = [Hiện có, mới bắt đầu] `qc/dms_face.py`: ghép skeleton theo người, trục mặt, cùng người ở frame lân cận; tính một lần, cache trong `JobData.features`, dùng chung cho các rule DMS. Feature khác (độ mở mí theo cặp, chuyển động chung của mặt, ROI ảnh…) thêm vào đây khi có rule cần; các số đo riêng của một rule vẫn tính trong `check()`.
- QC rule engine = `qc/engine.py`. [Hiện có.]
- QC result = `QCResult` / `Violation` → Issue CVAT + SQLite. [Hiện có, chỉ 2 mức error / warning.]

## Kết quả QC

**[Mục tiêu]** mỗi rule trên mỗi đối tượng / frame có một trong bốn kết quả:
- **PASS**: đã kiểm, không thấy vi phạm.
- **WARNING**: dấu hiệu bất thường, cần reviewer xác minh.
- **ERROR**: vi phạm rõ một điều kiện bắt buộc, đã xác nhận.
- **NOT_EVALUABLE**: thiếu dữ liệu hoặc bằng chứng không đủ tin cậy.

Rule chưa triển khai phải có trạng thái riêng, **không được coi là PASS**. Mỗi kết quả truy vết được tới rule, frame, đối tượng, landmark và số đo / bằng chứng.

**[Hiện có]** một phần:
- `Finding.status`: `violation` (mặc định) / `pass` / `not_evaluable`, kèm `Finding.measures` (số đo, bằng chứng). Engine biến `violation` thành `Violation` (`severity` error / warning theo `rules.yaml`, có `measures`); `pass` và `not_evaluable` vào `QCResult.passed` / `QCResult.not_evaluable` — **không tạo Issue, không làm bẩn object**.
- Rule cũ chỉ báo `violation` (PASS suy ra ngầm). Ba rule DMS-001…003 báo đủ PASS / WARNING / NOT_EVALUABLE theo từng đối tượng.
- Ở mức rule, `QCResult` còn có `rules_run`, `rules_not_applicable` (job thiếu label), `rule_errors` (rule lỗi khi chạy), `rules_disabled`.
- Chưa làm: hiện NOT_EVALUABLE / PASS lên Issue, dashboard và SQLite (chỉ có trong JSON run và script dry-run).
- Rule chưa có code nằm ở `rules/catalog.yaml` (hiện **trống**): hiển thị trên trang QC Auto nhưng không bao giờ chạy.
- Có `error` thì job bị chuyển state `rejected`.

## DMS Facial Landmarks

### [Mục tiêu] Cấu hình label: 8 label riêng trong CVAT

| Label | Loại | Landmark ID |
|---|---|---|
| `face` | Rectangle (bounding box) | không có keypoint |
| `long_may_trai` | Skeleton | 0–4 |
| `long_may_phai` | Skeleton | 5–9 |
| `song_mui` | Skeleton | 10–13 |
| `mat_trai` | Skeleton | 14–21 |
| `mat_phai` | Skeleton | 22–29 |
| `moi_ngoai` | Skeleton | 30–41 |
| `moi_trong` | Skeleton | 42–49 |

50 landmark trên 7 skeleton + 1 box `face`. **Không mặc định DMS là một skeleton `face_landmark` 50 điểm.**

- Frame có nhiều người: **phải ghép đúng các skeleton với box `face` của cùng một người trước khi kiểm** (gợi ý: group CVAT, `point_in_polygon` + `object_matching`). [Chưa làm.]
- Mắt trái: 14 đuôi mắt, 18 khóe mắt. Mắt phải: 22 khóe mắt, 26 đuôi mắt.
- Mắt trái nhắm: các cặp **(15,19), (16,20), (17,21)** gần trùng nhau theo guideline. Mắt phải nhắm: **(23,27), (24,28), (25,29)**.
- **Môi — đã có cấu hình tham chiếu (15/11/2026), chưa có rule.** Chi tiết ở mục "Cấu hình landmark môi" ngay dưới.

### Cấu hình landmark môi (`moi_ngoai` 30–41, `moi_trong` 42–49)

Nguồn: mô tả của người dùng ngày 15/11/2026 (theo ảnh tham chiếu môi ngoài và ảnh chụp CVAT môi trong) + **đối chiếu chỉ đọc với CVAT** (labels API của Job #93: sublabel, ID nội bộ, cạnh của skeleton; annotation frame 0 / 5 / 10 / 15). Trái / phải = **theo ảnh**, không phải trái / phải giải phẫu.

**ID landmark ≠ ID nội bộ CVAT.** ID landmark của guideline (30–49) là **tên sublabel** trong CVAT; CVAT cấp ID nội bộ riêng (Job #93: `moi_ngoai` = label 368, sublabel 369–380 cho tên `30`…`41`; `moi_trong` = label 381, sublabel 382–389 cho tên `42`…`49`; ID nội bộ khác nhau giữa các project). Code luôn tra điểm theo **tên sublabel**, không theo ID nội bộ hay thứ tự lưu.

**Môi ngoài `moi_ngoai` (12 điểm)**

| ID | Vị trí | ID | Vị trí |
|---|---|---|---|
| 30 | Mép miệng bên trái ảnh | 36 | Mép miệng bên phải ảnh |
| 31 | Viền môi trên, phía trái | 37 | Viền môi dưới, phía phải |
| 32 | Viền môi trên, trái gần giữa | 38 | Viền môi dưới, phải gần giữa (**không** phải mép miệng) |
| 33 | Viền môi trên, giữa | 39 | Viền môi dưới, giữa |
| 34 | Viền môi trên, phải gần giữa | 40 | Viền môi dưới, trái gần giữa |
| 35 | Viền môi trên, phía phải | 41 | Viền môi dưới, phía trái |

- Môi trên trái → phải: `30 → 31 → 32 → 33 → 34 → 35 → 36`; môi dưới phải → trái: `36 → 37 → 38 → 39 → 40 → 41 → 30`; vòng kín `30 → 31 → … → 41 → 30`.
- **Đã xác minh từ CVAT:** 12 sublabel tên 30…41; cạnh skeleton đúng vòng 30-31-…-41-30; trong annotation Job #93 (20 frame có `moi_ngoai`), 30 là điểm trái nhất và **36 là điểm phải nhất** ở mọi frame đã xem, 38 nằm trên viền dưới; 33 là chỗ lõm giữa viền môi trên.
- **Mâu thuẫn cần biết:** **hình mẫu skeleton** `moi_ngoai` trong CVAT (cách các nút được vẽ trong trình tạo label) đặt **38 ở mép phải** (x = 85, cùng độ cao với 30) và 36 trên viền trên; viền trên của mẫu là 31–37, viền dưới 39–41. Annotation thật không theo hình mẫu đó (36 là mép). Nên sửa hình mẫu cho annotator khỏi nhầm (việc của người quản lý project, QC không sửa). Rule môi theo bảng trên (36 là mép).
- **Cặp trên / dưới của môi ngoài:** (31,41) (32,40) (33,39) (34,38) (35,37). Người dùng xác nhận 41 là điểm dưới của 31 (15/11/2026); các cặp còn lại theo cùng cách đánh số đối xứng và khớp annotation Job #93 (gần cùng hoành độ).

**Môi trong `moi_trong` (8 điểm)** — cấu hình theo ảnh CVAT mới nhất, **thay thế** thứ tự cũ

| ID | Vị trí | ID | Vị trí |
|---|---|---|---|
| 42 | Đầu trái đường viền môi trong | 46 | Đầu phải đường viền môi trong |
| 43 | Trên, trái | 47 | Dưới, trái |
| 44 | Trên, giữa | 48 | Dưới, giữa |
| 45 | Trên, phải | 49 | Dưới, phải |

- Viền trên trái → phải `42 → 43 → 44 → 45 → 46`; viền dưới trái → phải `42 → 47 → 48 → 49 → 46`; vòng kín `42 → 43 → 44 → 45 → 46 → 49 → 48 → 47 → 42`.
- Cặp trên / dưới **đúng**: `INNER_LIP_PAIRS = [(43, 47), (44, 48), (45, 49)]`. Cặp **cũ, sai**: `(43, 49), (44, 48), (45, 47)` (viền dưới đánh từ phải sang trái).
- **Đã xác minh từ CVAT:** 8 sublabel tên 42…49; cạnh skeleton đúng vòng 42-43-44-45-46-49-48-47-42; hình mẫu đặt 43/47, 44/48, 45/49 cùng hoành độ; annotation Job #93 cũng vậy (lệch ≤ 1 px), 42 trái nhất, 46 phải nhất.
- Miệng đóng: ba cặp gần trùng nhau (Job #93 frame 0 / 5 / 10 / 15: miệng đóng, các cặp cách 2–3 px). Không bắt ba khoảng cách bằng nhau; **không dùng chính khoảng cách cặp để vừa suy ra miệng đóng vừa kiểm annotation miệng đóng**; phân biệt đóng / mở / cười / nói; điểm không thấy rõ theo quy ước occlusion đã xác nhận.

**Cấu hình cũ còn trong repo:** `scripts/create_sample_projects.py` (`face_landmark` cũ) đặt 47 bên phải, 49 bên trái và nối vòng 42→…→49.

### [Hiện có] Implementation cũ cần đối chiếu / điều chỉnh

- **Dọn ngày 15/11/2026 (người dùng yêu cầu):** đã xóa 6 rule cũ trên `face_landmark` 50 điểm (`EYEBROW_LR_ORDER`, `EYE_CORNER_LR_ORDER`, `NOSE_TOP_DOWN_ORDER`, `FACE_REGION_ORDER`, `EYE_LEFT_OCC_MIXED`, `EYE_RIGHT_OCC_MIXED`) cùng group "DMS – Face landmark 50 điểm", rule `FRAME_UNLABELED`, toàn bộ 8 rule dự kiến trong `catalog.yaml` (`SKELETON_LR_SWAP`, `LANDMARK_JUMP`, `EYE_CONTOUR_SLIDE`, `EVENT_TOO_LONG`, `TRACK_ID_SWITCH`, `TRACK_GAP`, `SEATBELT_NOT_ON_PERSON`, `BOX_KEYPOINT_GROUP_MISMATCH`) và 2 thuật toán `temporal_difference`, `optical_flow` (thư viện còn 12 kỹ thuật, đánh số lại 1–12). Thêm lại khi làm rule cần chúng (DMS-020…024, 027). Chỉ còn `scripts/create_sample_projects.py` (tạo project mẫu) dùng skeleton `face_landmark` cũ, và `POINT_HIDDEN_NOT_FLAGGED` vẫn bỏ qua label `face_landmark`.
- [Hiện có] `qc/dms_face.py` định nghĩa 8 label (`PART_POINTS`, tên sublabel CVAT = ID landmark, đã đối chiếu Job #93) và ghép skeleton theo người: group CVAT (khi mỗi group không trùng label) → một người / frame → box `face` chứa hơn nửa số điểm → không ghép được thì NOT_EVALUABLE. DMS-001…003 dùng cấu hình này; các rule DMS cũ (`EYEBROW_LR_ORDER`…) vẫn chạy trên `face_landmark`.
- Job #93 (task 59, project 12, 20 frame 1280×1024): đúng 8 label; ban đầu mỗi frame 5 skeleton (2 lông mày, 2 mắt, sống mũi); **từ 15/11/2026 có thêm `moi_ngoai` và `moi_trong` ở cả 20 frame** (miệng đóng ở các frame đã xem); không có box `face`, group = 0, không có track. CVAT lưu điểm của skeleton theo thứ tự tùy ý: luôn sắp theo ID, không theo thứ tự lưu. Lông mày trái ở frame 2–7 giống hệt nhau (nhiều khả năng sao chép).
- Job #93: nhãn `mat_trai` / `mat_phai` không có attribute (không có trạng thái mắt), mọi mắt mở, không điểm occluded; task là 20 ảnh rời `frame_001…020.jpg`, không có FPS / frame_filter → không biết khoảng thời gian thật; mặt dịch tới ~56 px giữa hai frame liền nhau (nhiều khả năng trích thưa).
- `POINT_HIDDEN_NOT_FLAGGED` bỏ qua label `face_landmark` (mắt nhắm làm điểm trùng có chủ đích); với 8 label cần bỏ qua đúng các cặp mí đối diện của `mat_trai`, `mat_phai` và các cặp (43,47) (44,48) (45,49) của `moi_trong` (miệng đóng), không bỏ cả label.

## Danh sách 27 DMS QC rule (mục tiêu)

Thay cho cách đánh số DMS của bản 31–32 luật cũ (`docs/tong-hop-luat-qc.html` vẫn dùng cách đánh số cũ). Repo **không có** file Word 27 rule; nội dung lấy từ yêu cầu ngày 15/11/2026. **Đã có code theo 8 label: DMS-001 … 016 và DMS-026** (DMS-009, DMS-014, DMS-026 chỉ có phần đo / so sánh + giao diện nhận bằng chứng trạng thái mắt / miệng, chưa có nguồn bằng chứng) (rule id `DMS_0xx_...`, tag `dms-0xx`); các rule còn lại chưa. Cột "Hiện có" ghi rule đã có code hoặc phần đã có trong rule khác; phương pháp: A = geometry, B = temporal, C = pixel.

| ID | Nội dung | Phương pháp | Hiện có |
|---|---|---|---|
| **Geometric — lông mày** | | | |
| DMS-001 | Các điểm lông mày sai thứ tự | A | **có code (8 label)**: `DMS_001_EYEBROW_ORDER` |
| DMS-002 | Landmark lông mày trái/phải bị gán nhầm | A | **có code (8 label)**: `DMS_002_EYEBROW_SIDE_SWAP` |
| DMS-003 | Đường viền lông mày gấp khúc / xoắn bất thường | A + B | **có code (8 label)**: `DMS_003_EYEBROW_SHAPE` |
| **Geometric — sống mũi** | | | |
| DMS-004 | 4 landmark sống mũi không gần một đường thẳng | A (+B) | **có code (8 label)**: `DMS_004_NOSE_STRAIGHT` |
| DMS-005 | Khoảng cách các landmark sống mũi không đều | A (+B) | **có code (8 label)**: `DMS_005_NOSE_SPACING` |
| DMS-006 | Landmark sống mũi đảo thứ tự trên → dưới | A | **có code (8 label)**: `DMS_006_NOSE_ORDER` |
| **Geometric — mắt** | | | |
| DMS-007 | Đuôi / khóe mắt không ở vị trí cực trị theo trục mắt | A (+C sau) | **có code (8 label)**: `DMS_007_EYE_CORNERS` |
| DMS-008 | Viền mắt xoắn, tự cắt, sai thứ tự điểm | A | **có code (8 label)**: `DMS_008_EYE_CONTOUR` |
| DMS-009 | Mắt nhắm nhưng các cặp landmark không trùng | A + bằng chứng độc lập (C) | **có code, chưa có nguồn trạng thái mắt** (luôn NOT_EVALUABLE): `DMS_009_EYE_CLOSED_PAIRS` |
| DMS-010 | Hình học mí mắt không nhất quán | A + B (+C) | **có code (8 label)**: `DMS_010_EYELID_CONSISTENCY` |
| DMS-011 | Hình dạng / vị trí hai mắt bất thường so với bộ phận khác | A + B | **có code (8 label)**: `DMS_011_EYE_PLACEMENT` |
| **Geometric — môi** | | | |
| DMS-012 | Hai mép môi không ở vị trí hợp lý | A | **có code (8 label)**: `DMS_012_MOUTH_CORNERS` |
| DMS-013 | Viền môi ngoài/trong xoắn hoặc sai thứ tự | A | **có code (8 label)**: `DMS_013_LIP_CONTOUR` |
| DMS-014 | Miệng đóng nhưng cặp landmark môi trong không trùng | A + bằng chứng độc lập (C) | **có code, chưa có nguồn trạng thái miệng** (luôn NOT_EVALUABLE): `DMS_014_MOUTH_CLOSED_PAIRS` |
| DMS-015 | Landmark môi trên/dưới không tương ứng | A + B | **có code (8 label)**: `DMS_015_LIP_CORRESPONDENCE` (môi ngoài + môi trong) |
| DMS-016 | Hình dạng miệng bất thường, méo, mất cân đối | A + B | **có code (8 label)**: `DMS_016_MOUTH_SHAPE` |
| **Geometric — toàn khuôn mặt** | | | |
| DMS-017 | Quan hệ vị trí giữa các bộ phận bất thường | A | chưa có |
| DMS-018 | Tỷ lệ các nhóm landmark bất thường | A (+ thống kê) | chưa có |
| DMS-019 | Nhóm trái/phải có dấu hiệu gán nhầm | A | một phần trong DMS-002 (lông mày) / DMS-011 (mắt) |
| **Temporal** | | | |
| DMS-020 | Landmark nhảy so với chuyển động chung của mặt | B | chưa có |
| DMS-021 | Hình dạng mắt / mũi / miệng đổi bất thường theo thời gian | B | một phần trong DMS-003 / 010 / 016 |
| DMS-022 | Trạng thái occluded bật/tắt bất thường | B | chưa có |
| DMS-023 | Facial skeleton mất một frame rồi xuất hiện lại | B | chưa có |
| DMS-024 | Khuôn mặt đổi track ID không hợp lý | B | chưa có |
| **Image-based** | | | |
| DMS-025 | Landmark mí mắt không khớp trạng thái mở/nhắm ước lượng từ ảnh | C | chưa có |
| DMS-026 | Landmark miệng không khớp mở/đóng ước lượng từ ảnh | C | **có phần so sánh, CHƯA có bộ phân tích ảnh** (luôn NOT_EVALUABLE): `DMS_026_MOUTH_IMAGE_STATE` |
| DMS-027 | Landmark không theo chuyển động vùng ảnh tương ứng | C (+B) | chưa có |

### Cách làm của DMS-001…003 (đã có code, ngưỡng còn là tạm)

- **DMS-001** `qc/rules/dms_001_eyebrow_order.py`: **tọa độ X là phương pháp chính**. Theo ID, X phải đi đúng chiều quy ước của từng label: `dms_face.X_ORDER` (hiện cả hai **tăng dần** từ trái qua phải ảnh, nguồn Guideline 2.A.1 "đánh số 0→4 rồi 5→9 từ trái qua phải của ảnh" — **cần người dùng xác nhận**; `None` = chưa xác nhận → NOT_EVALUABLE, không đoán). Bước ngược quá dung sai max(2 px, 2 % độ dài lông mày) = đảo thứ tự (báo cặp + điểm nghi nếu xác định được); mọi bước ngược = đánh số ngược cả chuỗi; chênh trong dung sai = "gần bằng nhau", không ép thứ tự. Đầu nghiêng > 15° (đo từ sống mũi hoặc lông mày → mắt, không phụ thuộc nhãn trái/phải) → chiếu lên trục ngang của mặt; không đo được độ nghiêng, lông mày gần thẳng đứng theo trục đang dùng, hoặc < 3 điểm hợp lệ → NOT_EVALUABLE. Không phụ thuộc DMS-002 (X theo ảnh, không theo nhãn trái/phải). Chưa dùng so sánh nhiều frame.
- **DMS-002** `dms_002_eyebrow_side_swap.py`: đường giữa mặt dựng không phụ thuộc nhãn (sống mũi; thiếu thì đường nối trung điểm 2 lông mày – trung điểm 2 mắt), xét mỗi bộ phận nằm phía nào (không dùng trục x, chịu được mặt nghiêng / ảnh lật). Một frame chỉ biết mắt và lông mày có mâu thuẫn không: "chỉ lông mày đổi" ≡ "chỉ mắt đổi", "đúng hết" ≡ "cả hai cùng đổi" về hình học. Nhóm sai được quyết bằng (1) phía của nhóm trái ở ≤ 4 frame đáng tin gần nhất (±5 frame, cùng người, phải đồng ý nhau, cần ≥ 2) hoặc (2) cách đánh số: đầu trong (4, 5, 18, 22) gần đường giữa mặt hơn đầu ngoài. Phân tích trái/phải là feature dùng chung `dms_face.side_verdict` (cache); `lr_problem` cho DMS-001/003 biết mặt nào có lỗi trái/phải: khi đó DMS-001 **không kết luận chiều** nhưng vẫn kiểm thứ tự bên trong theo hướng chính (PCA) của lông mày, DMS-003 so với hình mẫu cho phép lật gương / hình mẫu của lông mày bên kia và không dùng lông mày đó làm hình mẫu — để lỗi trái/phải không che lỗi khác trên cùng lông mày. Kết quả: DMS-002 **chỉ báo lông mày** — lông mày đổi (hoặc cả hai đổi) → WARNING trên lông mày, tiêu đề "Lông mày trái/phải bị gán đổi bên"; chỉ mắt đổi → DMS-002 PASS ("xem DMS-011") và **DMS-011** báo WARNING "Mắt trái/phải bị gán đổi bên" (một lần, trên `mat_trai`, ô bao hai mắt; dùng cùng `side_verdict`); không phân biệt được → NOT_EVALUABLE. Rule có thể ghi tiêu đề / cách sửa riêng cho từng trường hợp qua `Finding.title` / `Finding.hint` (mặc định lấy từ `rules.yaml`). Không bỏ phiếu theo số đông: lỗi giống nhau ở mọi frame → NOT_EVALUABLE (lông mày hoặc mắt) hoặc không bắt được (cả hai cùng đổi + đánh số đúng phía). Ngưỡng tạm `MIN_SIDE_OFFSET` 0,1 × khoảng cách hai mắt.
- **DMS-003** `dms_003_eyebrow_shape.py`: căn lông mày về hình mẫu bằng phép đồng dạng RANSAC (`geometric_registration`), phần dư vuông góc của từng điểm / độ dài lông mày; hình mẫu một frame = trung vị cả job cùng label (≥ 8 mẫu), hình mẫu thời gian = trung vị cùng người ở ±2 frame (≥ 2, bỏ các frame đã bất thường); robust z-score (MAD, sàn nhiễu 2 px) > 3,5. Thời gian dùng để xác nhận (mức "cao") hoặc phủ định (tư thế); chỉ riêng thời gian chỉ quyết khi job thiếu mẫu. Job #93: |z| lớn nhất thực tế 2,62; bắt được điểm dời ≥ 10 % độ dài lông mày (~10 px) gần như mọi frame, 8 % một phần, ≤ 5 % không.
- Thử không tác dụng phụ: `scripts/dryrun_rules.py --job <id> [--inject]` (chỉ GET; không import `issue_writer` / `runner` / `storage` / `groups`; `--inject` tạo lỗi giả lập trong bộ nhớ). Chạy trong container `cvat_auto_qc` (cùng mạng CVAT): `docker cp` script vào `/app/scripts/` rồi `docker exec`; trong Git Bash đặt `MSYS_NO_PATHCONV=1`.

- **DMS-004 / 005 / 006 (sống mũi, `song_mui` 10 trên → 13 dưới)** dùng feature `dms_face.nose_features` (cache): điểm theo ID, chiều dài 10–13, độ lệch của 11/12 khỏi đường 10–13, độ thẳng của các điểm còn lại khi bỏ từng điểm (chỉ ra điểm gây lệch, kể cả 10/13), ba đoạn đo **dọc** sống mũi (chiếu lên 10–13, nên lệch ngang chỉ thuộc DMS-004), khoảng cách Euclid và CV để tham khảo. DMS-004 / 005 không có ngưỡng cố định: dùng chung `dms_face.outlier_scores` + `outlier_verdict` (như DMS-003: robust z so với cả job, sàn nhiễu 2 px, + so với cùng người ±2 frame, frame lân cận xác nhận hoặc giải thích là tư thế). DMS-006: thứ tự trên → dưới theo Y (đầu nghiêng > 15° thì chiếu lên trục dọc mặt), hướng lấy **chỉ từ lông mày → mắt** (`face_down(use_nose=False)`, không dùng chính sống mũi đang kiểm) nên bắt được cả đảo ngược toàn bộ; frame lân cận đúng thứ tự chỉ ghi làm bằng chứng "thay đổi đột ngột". DMS-005 trả NOT_EVALUABLE khi thứ tự sai (để DMS-006 báo). Job #93: sống mũi thẳng và chia đều tuyệt đối ở mọi frame (đặt bằng mẫu skeleton), nên MAD = 0 và ngưỡng thực tế do sàn nhiễu quyết định (≈ 7 px trên sống mũi 73 px).

- **DMS-007 … 011 (mắt)** dùng feature `dms_face.eye_features(job, face, label)` (cache): điểm theo ID (bỏ outside / occluded: điểm occluded không bao giờ bị coi là sai), `EYE_LAYOUT` theo guideline (mắt trái 14 đuôi, 18 khóe, mí trên 14-15-16-17-18, mí dưới 18-21-20-19-14; mắt phải 22 khóe, 26 đuôi, mí trên 22-23-24-25-26, mí dưới 26-29-28-27-22; cặp (15,19) (16,20) (17,21) / (23,27) (24,28) (25,29)), trục mắt = PCA của mọi điểm (không chỉ hai đầu mắt), vị trí từng điểm trên trục, đầu mắt có ở hai đầu không (`extremum_gap`), đầu trong gần đường giữa mặt hơn đầu ngoài (`face_midline`: sống mũi, thiếu thì trung trực hai mắt — không phụ thuộc nhãn), khoảng cách / độ mở có dấu của từng cặp mí theo hướng xuống của mặt. Dung sai số học chung: max(2 px, 2 % chiều rộng mắt); hai điểm "trùng có chủ đích" (mắt nhắm) cách nhau ≤ 4 px (hai lần click). DMS-007: điểm vượt đầu mắt quá dung sai / đầu trong–ngoài đảo (mặt có lỗi trái/phải → để DMS-002). DMS-008: thứ tự mí theo trục, mí trên không nằm dưới mí dưới, vòng viền không tự cắt (bỏ qua chỗ hai điểm đối diện trùng nhau); đầu mắt sai → NOT_EVALUABLE (để DMS-007). DMS-009: chỉ áp dụng khi có **bằng chứng độc lập** `dms_face.eye_state` — attribute đã được guideline xác nhận (`EYE_STATE_ATTRIBUTE`, hiện `None`) hoặc `job.features[EYE_STATE_EVIDENCE]` do bộ phân tích khác (pixel, tương lai) cung cấp kèm cờ `reliable`; không có → NOT_EVALUABLE (Job #93: luôn vậy). DMS-010 kiểm **độ mở và hình dạng cả 8 điểm** của mắt, so với chính mắt đó ở frame lân cận (±2, bỏ frame đã bất thường) **và** cả job (cảnh báo khi cả hai cùng bất thường; một kết luận cho mỗi mắt): (A) độ mở ba cặp / chiều rộng mắt, trừ thay đổi chung của ba cặp (chớp mắt, quay đầu không bị báo); (B) hình dạng: khớp hình mắt tham chiếu (trung vị frame lân cận / cả job, `median_shape`) vào mắt đang xét bằng `fit_similarity_group_scale` (đồng dạng của cả mắt + độ mở riêng mí trên / mí dưới), mỗi điểm kiểm bằng **leave-one-out** (khớp bằng 7 điểm còn lại rồi đo điểm đó lệch bao nhiêu px / chiều rộng mắt), robust z theo từng điểm; chỉ nêu điểm có bằng chứng mạnh nhất là nghi vấn, điểm khác "có thể bị ảnh hưởng theo". Hình dạng không đánh giá khi thiếu / che điểm, frame tham chiếu đang nhắm, hoặc đầu mắt sai vị trí (DMS-007 báo); không đủ frame lân cận → NOT_EVALUABLE. DMS-011: căn **chỉ lông mày + sống mũi** (cần ≥ 2 trong 3 bộ phận; **không dùng mắt kia**: một mắt đặt sai là cụm 8 điểm nhất quán kéo lệch phép căn và làm mắt đúng bị báo nhầm — Job #93 frame 3) về `dms_face.typical_face` (trung vị cả job, `median_shape`) bằng RANSAC (điểm mốc lệch quá 6 px = 3 × độ chính xác click bị loại, cần ≥ 2 bộ phận còn khớp: lông mày đánh sai không kéo lệch phép đo mắt), đo **chỉ vị trí** tâm mắt (trung điểm hai đầu mắt: không đổi khi mí khép / mở, nên lỗi mí không lọt sang); `outlier_scores` + `outlier_verdict` (job + lân cận, giống tư thế thì không báo). Cảnh báo khi mắt lệch so với lông mày + mũi mà mắt kia vẫn đúng chỗ (khoảng cách tới mắt kia, vị trí trong box face ghi thêm làm bằng chứng); cả hai mắt cùng lệch một hướng → NOT_EVALUABLE (có thể chính mốc sai); tâm mắt ngoài box face → WARNING. Chiều rộng mắt chỉ ghi tham khảo, **không cảnh báo**. **Phân chia DMS-010 / 011**: DMS-010 = độ mở và hình dạng bên trong một mắt (cả 8 điểm; không xét vị trí cả mắt); DMS-011 = vị trí cả nhóm mắt (không xét độ mở / hình dạng mí); có test chứng minh mỗi loại lỗi chỉ một rule báo. Job #93 (giới hạn phát hiện đo bằng cài lỗi từng frame): DMS-007 điểm vượt khóe ≥ 3 px; DMS-010 một cặp khép riêng ≥ 30–40 % độ mở, điểm 14 kéo vào trong ≥ 8 px (4/4 frame; 4–6 px không), dữ liệu giả lập: đầu mắt ≥ 8–12 px, điểm mí ≥ 8–10 px (đầu mắt cần lệch nhiều hơn vì dự đoán đầu mắt là ngoại suy); DMS-011 dời ngang ≥ 20–24 px, dời dọc ≥ 20–30 px (phóng to không còn bị báo) — vị trí mắt so với lông mày / mũi trong job này tự dao động ±5–8 px và frame trích thưa nên frame lân cận ít giúp.

### Quyết định riêng khi triển khai

- **DMS-007**: trước mắt chỉ kiểm hai điểm đuôi / khóe mắt có nằm ở **hai đầu nhóm landmark mắt theo trục mắt** không (`convex_hull_extremum` + `angle_vector`, chiếu lên trục mắt, không theo trục x ảnh). Không khẳng định đúng pixel thật nếu chưa kiểm ảnh.
- **DMS-009**: **không dùng chính khoảng cách mí mắt vừa để xác định mắt nhắm vừa để kiểm annotation mắt nhắm** (lập luận vòng). Cần bằng chứng trạng thái mắt độc lập, ví dụ phân tích pixel đủ tin cậy; thiếu bằng chứng → NOT_EVALUABLE.
- **DMS-010**: **không** bắt ba cặp mí cách nhau bằng nhau. Thứ tự ưu tiên: (1) đo độ mở từng cặp; (2) chuẩn hóa theo kích thước mắt; (3) so mỗi cặp với chính nó qua các frame lân cận; (4) phát hiện cặp thay đổi bất thường khi các cặp khác ổn định; (5) xét khả năng chớp mắt thật, dùng OpenCV khi cần.
- **DMS-020**: phải trừ chuyển động chung của khuôn mặt (`geometric_registration`, RANSAC) để không báo sai khi người lái quay đầu.
- **DMS-025**: ước lượng trạng thái mắt từ ảnh là bài toán khó; Canny / contour không tự đảm bảo nhận đúng mí mắt. Thiếu bằng chứng → không kết luận chắc chắn.
- **DMS-027**: Lucas–Kanade optical flow ước lượng chuyển động vùng ảnh rồi đối chiếu chuyển động landmark; **phải kiểm chất lượng tracking** (ví dụ forward–backward error, trạng thái điểm), không tin vô điều kiện.
- **Rule môi (DMS-012…016, 026) — có code (15/11/2026).** Cấu hình ở mục "Cấu hình landmark môi". Feature dùng chung `dms_face.mouth_features(job, face)` (cache): điểm theo tên sublabel (bỏ outside / occluded), trục miệng = PCA của mọi điểm môi ngoài + trong, chiều trái → phải lấy từ **hướng mặt** (`face_right` từ `face_down`: lông mày / mắt / mũi, không dùng điểm môi), mỗi viền: chiều rộng, dung sai max(2 px, 2 % chiều rộng), vị trí trên trục, mép có ở cực trị không, vai trò trái / phải, thứ tự chuỗi môi trên / dưới (trái → phải), cặp môi trong (khoảng cách, lệch ngang, độ mở có dấu), bắt chéo / tự cắt (bỏ qua điểm trùng ≤ 4 px). `dms_face.mouth_state`: bằng chứng trạng thái miệng độc lập (attribute đã xác nhận — `MOUTH_STATE_ATTRIBUTE`, hiện `None` — hoặc `job.features[MOUTH_STATE_EVIDENCE]` có `kind` / `reliable`).
  - **DMS-012**: 30 / 36 và 42 / 46 là cực trị hai đầu theo trục miệng (điểm vượt mép quá dung sai → WARNING, nêu cả hai điểm); mép trái nằm bên phải mép phải theo hướng mặt → đảo; không có hướng mặt → NOT_EVALUABLE phần vai trò.
  - **DMS-013**: thứ tự chuỗi (đoạn đi ngược / cặp đảo), môi trong: điểm trên nằm dưới điểm đối diện (bắt chéo, cả ba = đánh số đảo), tự cắt; miệng đóng hợp lệ; mép sai → để DMS-012.
  - **DMS-014**: như DMS-009 (bằng chứng độc lập; cặp > 4 px khi miệng đóng → WARNING; mở → không áp dụng).
  - **DMS-015** (môi ngoài (31,41)…(35,37) và môi trong (43,47)…(45,49)): (1) điều kiện trực tiếp: điểm nằm ngang với điểm khác của viền đối diện hơn là với điểm đối diện của nó; (2) lệch ngang của cặp / chiều rộng môi trong qua `outlier_scores` + `outlier_verdict` (job + ±2 frame); điểm nghi = điểm có tỉ lệ vị trí giữa hai mép khác thường hơn. Thứ tự / tự cắt sai → để DMS-013.
  - **DMS-016**: như DMS-010 phần B cho cả miệng (12 + 8 điểm): hình miệng trung vị của frame lân cận / cả job, `leave_one_out_residuals` với đồng dạng + độ mở riêng 4 viền (ngoài trên / dưới, trong trên / dưới), robust z từng điểm; **mọi điểm có cặp trên / dưới (31–35, 37–41, 43–45, 47–49) chỉ xét lệch dọc** (lệch ngang là DMS-015), mép miệng xét cả hai chiều; **nhiều điểm sai cùng lúc**: điểm mạnh nhất bỏ khỏi phép khớp, các điểm còn lại chấm lại theo cùng thang (trung vị / MAD của job), điểm vẫn bất thường là lỗi riêng (tối đa 3), điểm hết bất thường mới là "ảnh hưởng theo" (Job #93 Issue #186: 30 kéo lên → DMS-016, 31 kéo ngang → DMS-015); môi trong ở frame tham chiếu đang khép → bỏ các điểm đó; mép / thứ tự / tự cắt sai → để DMS-012 / 013.
  - **DMS-026**: chỉ dùng bằng chứng `kind = "pixel"` đủ tin cậy; ảnh mở mà annotation đóng (ba cặp ≤ 4 px) → WARNING; ảnh đóng mà annotation mở → để DMS-014. **Chưa có bộ phân tích ảnh** (chưa tải ảnh, chưa cài OpenCV): luôn NOT_EVALUABLE.
  - Job #93 (20 frame, miệng đóng mọi frame): DMS-012 / 013 / 015 / 016 PASS 20/20, DMS-014 / 026 NOT_EVALUABLE 20/20; mỗi lỗi giả lập chỉ một rule báo. Mức phát hiện (cài từng lỗi, 4 frame): 38 xuống / 33 lên ≥ 8–10 px, 47 lệch ngang ≥ 8 px; điểm môi trong lệch dọc (44 lên) **không** bắt được trên Job #93 vì miệng luôn đóng (trừ khi có bằng chứng miệng đóng cho DMS-014).

## Thư viện thuật toán

Danh mục kỹ thuật (ban đầu 14, nay 12) là **nhóm phương pháp / phép đo / bài toán**, không phải thuật toán chuẩn có một tác giả. Phân biệt *kỹ thuật* (ví dụ Object Matching) với *thuật toán cụ thể* (ví dụ Hungarian). Được dùng thêm PCA, RANSAC, Hungarian, Canny, CLAHE và thuật toán truyền thống khác khi cần. Không tạo thuật toán mới nếu cái đã có giải quyết được.

| # | Nhóm | Kỹ thuật | Khóa trong code | [Hiện có] |
|---|---|---|---|---|
| 1 | A Basic Geometry | Euclidean Distance | `euclidean_distance` | có code |
| 2 | A | IoU / Overlap Ratio | `iou_overlap` | có code |
| 3 | A | Point-in-Polygon | `point_in_polygon` | có code (ray casting) |
| 4 | A | Point-to-Line Distance | `point_line_distance` | có code |
| 5 | A | Angle / Vector Analysis | `angle_vector` | có code |
| 6 | B Shape & Topology | Polygon Validity | `polygon_validity` | có code |
| 7 | B | Convex Hull / Extremum | `convex_hull_extremum` | có code (Andrew's monotone chain) |
| 8 | B | Geometry Topology | `geometry_topology` | có code |
| 9 | B | Shape Ratio | `shape_ratio` | có code (EAR / MAR) |
| 10 | C Statistics | Statistical Outlier Detection | `statistical_outlier` | có code (z-score, IQR, MAD, rolling median) |
| 11 | D Temporal & CV | Object Matching | `object_matching` | có code (Hungarian tự viết) |
| 12 | D | Geometric Registration | `geometric_registration` | có code (Umeyama, affine, RANSAC, `median_shape`, `fit_similarity_group_scale`, `leave_one_out_residuals`) |

- [Hiện có] Code ở `qc/algorithms/` (12 file, Python thuần), mô tả ở `qc/algorithms/algorithms.yaml` (`groups`; mỗi kỹ thuật có `number`, `group`, `nature`, `how`, `methods`, `input` / `output`, `usage`, `limitations`, `functions`; `references` chỉ ghi khi xác minh được). Test: `tests/test_algorithms.py`. Temporal Difference (cũ #11) và Optical Flow (cũ #13) đã bỏ ngày 15/11/2026.
- [Mục tiêu] Khi cần xử lý ảnh có thể thêm thuật toán xử lý ảnh truyền thống (ROI, CLAHE, Canny, contour) vào thư viện, và có thể thay phần tự viết bằng NumPy / SciPy / OpenCV nếu có lợi (giữ nguyên giao diện hàm để rule không phải sửa).
- Khóa `no:` trong YAML bị đọc thành `False` → số thứ tự dùng khóa `number`.

## [Hiện có] Kiến trúc đang chạy

```
CVAT: người dùng bấm nút "Chạy QC" (service/static/qc-status.js chèn vào trang CVAT)
  → popup liệt kê các job CVAT cho người đó thấy (GET /qc-api/my-jobs, đọc bằng session của họ)
  → tích chọn job, bấm "Tiến hành QC Auto" (POST /qc-api/run)
  → service/app.py (FastAPI): kiểm tra đăng nhập + quyền xem job, trả lời ngay rồi chạy nền từng job
  → qc/groups.py: job này chạy rule nào (rules/groups.yaml: group theo project / task / job)
  → qc/rules_config.py: đọc rules/rules.yaml, gắn mỗi entry với class rule cùng id
  → qc/runner.py · run_job():
       qc/adapter.py       CVAT API (cvat-sdk) → JobData / Shape (nội suy track nếu là video; chưa tải ảnh)
       qc/engine.py        gọi từng rule theo thứ tự file → Finding → Violation → QCResult
       qc/issue_writer.py  đối chiếu với Issue [AUTO-QC] đang mở: còn → giữ + bình luận, hết → resolve, mới → tạo; có error thì trả job (rejected)
       qc/storage.py       lưu JSON (out/runs/) + SQLite (out/qc.sqlite)
  → CVAT: popup theo dõi tiến trình từng job; qc-status.js còn hiện badge QC trên thẻ job,
    khung Issue [AUTO-QC], nút "Báo lỗi rule này" (ticket)
```

Hai giao diện, cùng nằm sau traefik của CVAT (`localhost:8080`):
- **QC Auto** (`/qc-api/static/qc-auto.html`, mở từ CVAT: lớp phủ dưới header ở các trang danh sách; **tab mới** khi đang ở màn hình gán nhãn của job — mục menu, "Xem ticket", "Xem tổng hợp": tab mới mở trang `/jobs#qc-auto/<trang>` của CVAT, giữ header, rồi tự hiện QC Auto đúng trang; đích cũng được gửi qua localStorage phòng khi CVAT bỏ phần `#`): tab *Rule & thuật toán* (thuật toán gom theo nhóm A–D, chữ ký hàm đọc từ code), *Group rule*, *Ticket lỗi*, *Dashboard*.
  Dashboard là trang gốc, số liệu từ `qc/stats.py` qua `/qc-api/dashboard`: *Tổng quan* (sạch ngay lần đầu, số lần QC đến khi sạch, mật độ lỗi, job chưa từng QC), *Theo job* (lịch sử từng lần QC: lỗi mới / lặp lại / đã sửa), *Sức khỏe rule* (báo quá nhiều, chưa từng báo, lỗi khi chạy, ticket báo nhầm).
- Dashboard Streamlit cũ (`/qc`, thư mục `dashboard/`) vẫn chạy nhưng không còn được link tới; `dashboard/auth.py` vẫn được service dùng.

Nguyên tắc:
- Tách **"rule là gì"** (YAML: mô tả, phân loại, mức độ, câu trong Issue) khỏi **"kiểm như thế nào"** (class Python: thuật toán, ngưỡng).
- Engine chỉ làm việc với cấu trúc dữ liệu chung (`JobData`, `Shape`, `Finding`, `Violation`), không phụ thuộc CVAT, không chứa kiến thức nghiệp vụ.
- Thuật toán chỉ đo; rule quyết định rồi `yield Finding` (thấy gì, ở đâu); engine ghép thông tin của rule thành `Violation`.
- Một rule hỏng không làm hỏng cả lần QC: engine bắt lỗi, ghi vào `rule_errors`, chạy tiếp.
- Chống lỗi dây chuyền: rule chạy theo thứ tự trong `rules.yaml`; object đã bị báo `error` thì các rule có `skip_tainted: true` chạy sau bỏ qua nó.
- Mỗi lỗi truy vết được về rule (`rule_id`); mỗi rule có ghi chú nguồn (`source`, chỉ là chữ).
- QC chạy được trên job ở stage `annotation`, bất kể state.
- "Job của tôi" = những job CVAT cho người đó thấy (annotator: job mình làm; admin: mọi job). Service không tự quyết quyền, chỉ hỏi CVAT bằng session của trình duyệt.

## Cấu trúc thư mục [Hiện có]

```
cvat-auto-qc/
├── rules/
│   ├── rules.yaml        # mọi rule đã có code (25): mô tả, phân loại, severity, title/hint, source
│   ├── catalog.yaml      # rule lên ý tưởng, chưa có class (hiện trống): chỉ hiển thị, không chạy
│   ├── taxonomy.yaml     # danh mục phân loại: domains, error_types, objects → parts (area)
│   ├── groups.yaml       # group rule: job nào chạy rule nào (trang QC Auto ghi, đừng sửa tay)
│   ├── changelog.jsonl   # nhật ký thay đổi group
│   └── .history/         # bản sao lưu trước mỗi lần ghi
├── qc/
│   ├── algorithms/       # MỖI THUẬT TOÁN MỘT FILE, phẳng. base.py = AlgorithmMixin. 12 file (12 kỹ thuật)
│   │   └── algorithms.yaml   # mô tả 12 kỹ thuật + 4 nhóm A–D cho trang QC Auto
│   ├── rules/            # MỖI RULE MỘT FILE, phẳng, tên file = id viết thường. base.py = Rule (+ hàm đọc dữ liệu)
│   ├── model.py          # Shape (có group, track_id), Point, JobData, LabelSpec, Finding, Violation
│   ├── context.py        # CheckContext: cửa sổ rule nhìn vào job (lọc shape, giấu object tainted; hidden())
│   ├── dms_face.py       # DMS 8 label: PART_POINTS, ghép skeleton theo người, trục mặt, frame lân cận (feature, cache)
│   ├── adapter.py        # đọc annotation từ CVAT API qua cvat-sdk → JobData (chưa tải ảnh)
│   ├── geometry.py       # mảnh hình học cấp thấp dùng chung (distance, orient, segments_intersect) + giải mã mask CVAT
│   ├── rules_config.py   # đọc rules.yaml ĐỂ CHẠY (nghiêm: sai là báo lỗi) → list[Rule]
│   ├── rule_store.py     # đọc rules.yaml + catalog.yaml ĐỂ HIỂN THỊ (dễ dãi, không ghi gì)
│   ├── taxonomy.py       # đọc taxonomy.yaml
│   ├── groups.py         # đọc/ghi groups.yaml, chọn rule cho job
│   ├── engine.py         # vòng lặp chạy rule → QCResult
│   ├── runner.py         # run_job(): xương sống adapter → engine → issue_writer → storage
│   ├── issue_writer.py   # Issue [AUTO-QC] trên CVAT (mã lỗi ổn định, đối chiếu giữa các lần QC), trả job
│   ├── rule_hints.py     # tên lỗi / cách sửa của Issue: title, hint của rule (mặc định = description)
│   ├── rule_text.py      # câu "Cách kiểm" = docstring của class rule
│   ├── library.py        # dữ liệu cho trang QC Auto (rule ↔ thuật toán; chữ ký hàm đọc từ code)
│   ├── stats.py          # số liệu cho tab Dashboard (đọc SQLite)
│   ├── tickets.py        # ticket báo lỗi rule (SQLite)
│   └── storage.py        # lưu kết quả QC (SQLite)
├── service/
│   ├── app.py            # FastAPI: /qc-api/... (my-jobs, run, status, dashboard, library, groups, tickets) + /webhook
│   ├── watcher.py        # chỉ dùng khi QC_AUTO_RUN=true: quét định kỳ job đã nộp
│   ├── status.py         # trạng thái QC theo job (badge)
│   └── static/           # qc-auto.html (trang QC Auto), qc-status.js (chèn vào CVAT: nút Chạy QC, badge, Issue)
├── dashboard/            # auth.py (xác định người dùng từ session CVAT) + dashboard Streamlit cũ (không còn link tới)
├── cvat-overlay/         # chèn qc-status.js vào giao diện CVAT (nginx sub_filter)
├── scripts/              # create_sample_projects.py (DMS = face_landmark cũ, chưa cập nhật 8 label), dryrun_rules.py (chạy rule CHỈ ĐỌC), đăng ký webhook
├── tests/                # pytest; fixtures/rules/rules.yaml + demo_rules.py là rule chỉ dùng cho test
├── docs/                 # tong-hop-luat-qc.html: bảng tổng hợp 31 luật (đánh số cũ, chưa theo 27 rule DMS)
├── cli.py                # python cli.py --job <id>   |   python cli.py --list-rules
├── .env                  # CVAT_URL, tài khoản qc_bot, WEBHOOK_SECRET (không commit, không in ra)
└── docker-compose.yml    # qc-service + qc-dashboard, chạy chung mạng với CVAT
```

## Rule = class Python + entry YAML, nối với nhau bằng `id`

Thuật toán (mixin) chỉ đo, phần lớn là `@staticmethod` (hàm thuần trên tọa độ), ví dụ `qc/algorithms/shape_ratio.py`:

```python
class ShapeRatioMixin(AlgorithmMixin):
    name = "shape_ratio"                    # khóa của thuật toán (algorithms.yaml: number 9, group B)

    @staticmethod
    def box_dimensions(box):                # (x1, y1, x2, y2) -> (rộng, cao)
        return box[2] - box[0], box[3] - box[1]
```

Rule quyết định, ví dụ `qc/rules/box_too_small.py`:

```python
class BoxTooSmall(Rule, ShapeRatioMixin):
    """Box (hoặc ellipse) có chiều rộng hoặc chiều cao nhỏ hơn {MIN_WIDTH} × {MIN_HEIGHT} px."""
    id = "BOX_TOO_SMALL"
    MIN_WIDTH = 2
    MIN_HEIGHT = 2

    def check(self, job, ctx):
        for s in ctx.shapes(types=("rectangle", "ellipse")):
            w, h = self.box_dimensions(s.bbox())                 # thuật toán đo
            if w < self.MIN_WIDTH or h < self.MIN_HEIGHT:        # rule so ngưỡng
                yield Finding(f"{w:.1f} × {h:.1f} px", s.frame, s)
```

Rule chỉ đọc dữ liệu (thuộc tính, schema, cờ, frame trống) là `class X(Rule)`, không mixin. Lớp `Rule` có sẵn: `skeletons`, `visible_point`, `points_xy`, `require_points`, `require_attribute`, `require_label_kind`.

Entry trong `rules/rules.yaml`:

```yaml
rules:
  - id: BOX_TOO_SMALL          # cùng id với class
    domain: common             # common | dms | oms            (taxonomy.yaml)
    area: box                  # bộ phận                        (taxonomy.yaml)
    error_type: geometry       # loại lỗi                       (taxonomy.yaml)
    description: Box nhỏ bất thường (thường do click nhầm)
    severity: error            # error = trả job; warning = chỉ nhắc
    source: "Luật chung: box quá nhỏ"
    title: "Box quá nhỏ"       # tên lỗi annotator thấy trong Issue (mặc định = description)
    hint: "kéo box to hơn, hoặc xóa nếu vẽ nhầm."   # cách sửa
    # tùy chọn: tags, note, skip_tainted
```

Quy ước (có test kiểm, xem `tests/test_rule_classes.py`, `tests/test_library.py`):
- Mixin: tên `<Xxx>Mixin`, có `name` duy nhất, **không có state** (không `__init__`, không `self.x = ...`); mọi thứ thay đổi theo rule truyền qua tham số. Tên hàm không trùng giữa các mixin. Mỗi hàm public của mixin phải có mô tả trong `functions:` của `algorithms.yaml` (và ngược lại).
- Rule: `id` VIẾT_HOA, có `check(self, job, ctx)`, có docstring. Docstring là câu "Cách kiểm" trên trang QC Auto; `{HANG_SO}` trong docstring được thay bằng hằng số của class.
- Rule cần label riêng khai báo `labels = (...)`; job thiếu label đó → rule "không áp dụng".
- **Ngưỡng và tham số nằm trong class**, không bao giờ trong YAML (ghi vào YAML là báo lỗi).
- Mỗi rule trong `rules.yaml` phải có class, và ngược lại.
- Rule DMS mới đặt id `DMS_0xx_<MÔ_TẢ>` (file `dms_0xx_<mô_tả>.py`, class `Dms0xx<MôTả>`) và tag `dms-0xx`; id không được có dấu `-`.

### Thêm rule mới

1. Tạo `qc/rules/<id_viết_thường>.py` với class kế thừa `Rule` + mixin cần dùng. (Cần thuật toán mới thì thêm file trong `qc/algorithms/`, một dòng import trong `qc/algorithms/__init__.py`, và mô tả trong `algorithms.yaml`.)
2. Thêm entry cùng `id` vào `rules/rules.yaml`, có `title` / `hint` (nếu rule đang nằm trong `catalog.yaml` thì chuyển sang, bỏ `algorithms` / `check` / `needs`).
3. Build lại, rồi bật rule trong **Group rule** trên trang QC Auto.

Không phải đăng ký ở đâu khác: `qc/rules/__init__.py` tự import mọi file trong thư mục, class tự ghi vào `RULE_CLASSES` theo `id`.

## Bật/tắt rule: Group rule

`rules/groups.yaml` (sửa qua trang QC Auto): mỗi group có phạm vi (tất cả / project / task / job) và danh sách rule bật/tắt. Một job chạy **hợp** các rule đang bật của mọi group đang bật có phạm vi chứa job đó. Trường `enabled` trong `rules.yaml` chỉ còn tác dụng với CLI; service bỏ qua nó khi có `groups.yaml`.

## [Hiện có] Rule đang có code

- **25 rule có code** — DMS 8 label (17): `DMS_001_EYEBROW_ORDER`, `DMS_002_EYEBROW_SIDE_SWAP`, `DMS_003_EYEBROW_SHAPE`, `DMS_004_NOSE_STRAIGHT`, `DMS_005_NOSE_SPACING`, `DMS_006_NOSE_ORDER`, `DMS_007_EYE_CORNERS`, `DMS_008_EYE_CONTOUR`, `DMS_009_EYE_CLOSED_PAIRS`, `DMS_010_EYELID_CONSISTENCY`, `DMS_011_EYE_PLACEMENT`, `DMS_012_MOUTH_CORNERS`, `DMS_013_LIP_CONTOUR`, `DMS_014_MOUTH_CLOSED_PAIRS`, `DMS_015_LIP_CORRESPONDENCE`, `DMS_016_MOUTH_SHAPE`, `DMS_026_MOUTH_IMAGE_STATE` (warning, `enabled: false`; bật qua Group rule); chung (8): `OUT_OF_IMAGE`, `BOX_TOO_SMALL`, `DUPLICATE_BOX`, `MISSING_REQUIRED_ATTR`, `INVALID_POLYGON`, `MASK_BOX_MISMATCH`, `SKELETON_POINT_MISMATCH`, `POINT_HIDDEN_NOT_FLAGGED`.
  Không dùng thuật toán (kiểm dữ liệu): `MISSING_REQUIRED_ATTR`, `SKELETON_POINT_MISMATCH`.
- `catalog.yaml` hiện **không có rule dự kiến** (đã dọn 15/11/2026).

## Dữ liệu

- Dữ liệu công khai, tự trích frame để thử. Bộ thử ban đầu khoảng **20 frame DMS**: tự gán nhãn đúng rồi **cố ý tạo lỗi** để đo khả năng phát hiện.
- Optical flow, chớp mắt và rule thời gian cần **frame liên tiếp, gần nhau**; frame trích quá thưa không phản ánh chuyển động liên tục.
- Không dùng dataset hoặc guideline nội bộ chưa được phép. Kiểm tra license của dataset công khai (DMD, YawDD, WFLW, SVIRO…).
- [Hiện có] Skeleton `face` 9 điểm (mắt 11–19), `eye_state`, `phone_usage`, box `phone` chỉ còn dùng trong test (`tests/demo_rules.py`).

## Lệnh hay dùng

```bash
# test (chạy trong Docker)
MSYS_NO_PATHCONV=1 docker run --rm -v "D:\AIThucChien\cvat-auto-qc:/src" -w /src cvat-auto-qc:latest python -m pytest -q

# build lại và chạy service + dashboard (CVAT phải đang chạy)
docker compose up -d --build

# chạy QC tay cho một job / liệt kê rule và thuật toán
python cli.py --job <id>
python cli.py --list-rules
```

Sửa `rules/*.yaml` có hiệu lực ngay (thư mục được mount); sửa code trong `qc/` phải build lại.

## Lộ trình

- **Tuần 1:** CVAT (Docker), repo, project CVAT, `model.py`, adapter qua cvat-sdk, engine + rule chung, CLI. (xong)
- **Tuần 2:** rule DMS (trên `face_landmark`), Issue writer, service + nút Chạy QC, trang QC Auto. (xong)
- **Tuần 3:** dashboard (xong), thư viện kỹ thuật (xong; còn 12 sau khi dọn); còn lại: chuyển DMS sang 8 label + ghép skeleton ↔ box `face`, các rule trong 27 DMS rule, đo hiệu quả, báo cáo, demo.

## Lưu ý kỹ thuật khi tích hợp CVAT

- CVAT 2.74.1 chạy Docker; traefik ở `localhost:8080`. `cvat-sdk` phải cùng phiên bản với server.
- CVAT trong Docker không gọi được `localhost` của host: dùng `host.docker.internal` hoặc cùng docker-compose network.
- Trả lời request ngay, chạy QC bằng background task (các job chạy lần lượt).
- Danh sách job và quyền chạy đọc từ CVAT bằng session của trình duyệt (`dashboard/auth.py · cvat_get_as_user`); việc ghi Issue và đổi state do tài khoản `qc_bot` làm.
- Chỉ khi bật `QC_AUTO_RUN=true`: webhook phải bỏ qua event do `qc_bot` gây ra và chỉ xử lý khi state chuyển sang `completed` (tránh vòng lặp).
- Issue `[AUTO-QC]` **không bị đóng rồi tạo lại** mỗi lần QC. Mỗi vấn đề có mã ổn định `RULE#hash(rule, frame, đối tượng, điểm)` ghi ở dòng "Mã lỗi", kèm mã `obj:hash(frame, đối tượng, rule)` (dòng mới nhất trong các bình luận là trạng thái hiện tại). Lần QC sau so với Issue đang mở của bot, cùng frame, theo thứ tự: chung mã → **cùng rule trên cùng đối tượng** (điểm nghi / số đo đổi sau khi sửa một phần: vẫn là vấn đề đó, bình luận "thay đổi", không phải "đã sửa" + "mới") → cùng rule nếu Issue chưa ghi mã (Issue cũ). Giống hệt → giữ, bình luận "🔁 Vẫn còn"; đổi một phần → giữ, bình luận đã sửa / thay đổi / mới + mã mới; hết → bình luận "✅ Đã sửa" rồi resolve; chưa từng có → tạo Issue mới; cùng mã (hoặc cùng đối tượng + rule) xuất hiện lại trên Issue mà **bot** đã đóng (bình luận cuối "✅ Đã sửa") → **mở lại** Issue đó, bình luận "🔁 Xuất hiện lại". **Một Issue cho mỗi vấn đề = một rule trên một đối tượng ở một frame** (người dùng yêu cầu 15/11/2026: không gộp các lỗi của một đối tượng; mỗi Issue có tiêu đề, cách sửa và ô bao điểm của riêng nó). Issue cũ đang gộp nhiều vấn đề được tách: giữ một vấn đề, các vấn đề còn lại sang Issue riêng với bình luận "Tách sang Issue riêng" (không ghi "Đã sửa"). Nếu một Issue có nhiều vi phạm (cùng rule, cùng đối tượng) thì dòng đầu là "N vấn đề trên <label>", ngay dưới là mỗi lỗi một dòng (tooltip CVAT chỉ hiện ~8 dòng đầu). Mỗi lần QC giữ / cập nhật / mở lại Issue, bot **viết lại bình luận đầu tiên** (thứ CVAT hiện trên nhãn và tooltip) và **ô Issue** theo các lỗi hiện tại; lịch sử thay đổi nằm ở các bình luận sau. Issue người tạo hoặc người resolve không bị đụng (annotator tự resolve mà lỗi còn → Issue mới). Ticket tìm Issue theo mọi bình luận của nó.
- Annotation dạng track qua API chỉ có keyframe → adapter tự nội suy.
- [Chưa làm] Ảnh frame cho phân tích pixel phải tải từ chính CVAT nội bộ (qua cvat-sdk) và xử lý trên máy chạy service; không đưa ảnh ra ngoài.
- In thử payload webhook thật trước khi viết điều kiện lọc (cấu trúc phụ thuộc phiên bản CVAT); payload được lưu ở `out/webhooks/`.
- Trang nhúng trong CVAT phải tự khai báo header COEP (`credentialless`), nếu không sẽ bị chặn.

## Điểm còn mở (chờ người dùng xác nhận)

- Môi (cấu hình đã có, 15/11/2026): (1) xác nhận với người quản lý guideline rằng 36 là mép phải môi ngoài và sửa **hình mẫu skeleton `moi_ngoai`** trong CVAT (đang vẽ 38 ở mép phải); (2) cặp đối ứng trên / dưới của môi ngoài (nếu cần cho DMS-015); (3) nguồn độc lập cho trạng thái miệng đóng (DMS-014, DMS-026); (4) quy ước occlusion của điểm môi; (5) dữ liệu có miệng mở / nói / cười để kiểm DMS-014…016 (Job #93 đang toàn miệng đóng).
- Hiệu chỉnh ngưỡng tạm của DMS-001…003 trên dữ liệu đã duyệt (hiện chỉ có Job #93, 20 frame, một người).
- Cách ghép skeleton ↔ box `face` khi nhiều người: annotator có dùng group CVAT không, hay phải ghép theo vị trí.
- Ánh xạ ERROR / WARNING / NOT_EVALUABLE sang Issue CVAT và việc trả job (`rejected`) — hiện chỉ `error` mới trả job.
- Nguồn bằng chứng độc lập cho trạng thái mắt (DMS-009, DMS-025) và mức tin cậy tối thiểu.
