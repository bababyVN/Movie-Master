# Hướng dẫn sử dụng AI Movie Auto Editor

Đầu vào: **file SRT** + **thư mục phim**. Đầu ra: hàng trăm/nghìn clip MP4 3–5 giây đánh số để kéo vào CapCut.

## 1. Cài đặt (một lần)
1. Cần có Python 3.11+ và FFmpeg trong PATH.
2. Chạy `install.bat` (tải khoảng 3 GB lần đầu).

## 2. Chuẩn bị phim
- Đặt tên file theo dạng `Tên phim (Năm).mp4`, ví dụ `Gilda (1946).mkv`, `Show Boat (1936).mp4`.
  Máy dùng tên này để biết kịch bản đang nhắc phim nào.
- Ưu tiên bản **không có phụ đề in cứng** trên hình. Máy sẽ cảnh báo nếu phát hiện.
- Mỗi phim chỉ phân tích **một lần**; lần sau dùng lại kho (`AME_library`).

## 3. Gắn tên nhân vật (khuyến nghị, ~5 phút cho mỗi diễn viên)
```
run.bat faces --movies "D:\Phim\Rita"
```
- Mở các ảnh trong `AME_library\faces_review\`: mỗi hàng là một nhóm khuôn mặt.
- Mở `persons.txt`, ghi tên sau dấu `=` cho nhóm bạn nhận ra (đúng chính tả như trong kịch bản), ví dụ
  `cluster 0 (404) = Rita Hayworth`. Nhiều nhóm có thể cùng một tên (góc nghiêng, tuổi khác nhau).
- Lưu tên: `run.bat faces --apply "...\AME_library\faces_review\persons.txt"`
- Máy **không bao giờ** tự đoán danh tính. Dòng `# looks like:` chỉ là gợi ý.

## 4. Tạo video
Cách dễ: chạy `make_video.bat` và trả lời các câu hỏi. Hoặc:
```
run.bat run --srt "D:\Video12\script.srt" --movies "D:\Phim\Video12" --out "F:\Output\Video12" --llm manual
```
Chế độ `--llm`:
| Chế độ | Chi phí | Cách dùng |
|---|---|---|
| `manual` (mặc định) | 0 USD | Máy tạo file `llm\prompt_*.txt`. Copy toàn bộ vào ChatGPT/Claude/Gemini, dán câu trả lời JSON vào file `answer_*.json` cùng tên, rồi chạy lại lệnh. |
| `openrouter` | vài cent/video | Điền `OPENROUTER_API_KEY` trong `.env`. Chọn model bằng `--llm-model` (tên model xem tại openrouter.ai/models, ví dụ `google/gemini-2.5-flash`). Giới hạn chi phí `--llm-budget 1.0`. |
| `ollama` | 0 USD | Cần cài Ollama và model, ví dụ `--llm-model qwen3:8b`. Chất lượng thấp hơn. |
| `none` | 0 USD | Không dùng LLM, chất lượng chọn cảnh thấp nhất. |

Muốn xem trước khi render: thêm `--no-render`, mở `report.html`, rồi chạy lại không có `--no-render`.
Muốn sửa kế hoạch hình ảnh: sửa `visual_plan.json` (nhân vật, phim, mô tả cảnh) rồi chạy lại.
Chạy lại cùng lệnh = tiếp tục (resume), clip đã render đúng sẽ được bỏ qua.

## 5. Kết quả trong thư mục output
- `clips\0001_ch12.mp4 ...` : clip 3–5 giây, 24 fps, 1080p, không tiếng, viền đen cho phim 4:3.
- `master_video.mp4` : toàn bộ clip nối liền (đặt ở 00:00 cùng voice là khớp).
- `report.html` : xem nhanh mọi clip. Viền vàng = độ tin cậy thấp, đỏ = thiếu footage.
- `missing_scenes.csv` : đoạn thiếu footage, đoạn cần tư liệu thật, phim được nhắc nhưng chưa có.
- `timeline.csv` : clip nào lấy từ phim nào, giây thứ mấy, ứng với câu nào, 5 phương án thay thế (trong `timeline.json`).
- `render_report.json` : kết quả kiểm tra số frame (PASS/FAIL).

## 6. Đưa vào CapCut
1. Tạo project **24 fps** (cùng FPS với lệnh `--fps`).
2. Cách chắc chắn nhất: kéo `master_video.mp4` và voice vào 00:00.
3. Hoặc import thư mục `clips`, sắp xếp theo tên, kéo tất cả vào timeline. Tắt transition tự động.

## 7. Lệnh khác
- Tìm cảnh bằng mô tả: `run.bat search "woman singing on a stage" --movies "D:\Phim"`
- Chỉ phân tích phim (chạy qua đêm): `run.bat index --movies "D:\Phim"`

## 8. Lỗi thường gặp
- `ffmpeg not found`: cài FFmpeg và thêm thư mục `bin` vào PATH.
- Thoát với mã 3: đang chờ bạn dán câu trả lời LLM (chế độ manual).
- Nhiều clip viền đỏ: thiếu phim phù hợp → xem `missing_scenes.csv`, bổ sung phim rồi chạy lại.
- Clip sai người: kiểm tra lại `persons.txt` (nhóm bị gắn nhầm tên), lưu lại và chạy lại.
