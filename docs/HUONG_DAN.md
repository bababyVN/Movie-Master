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

### Chia thư mục theo chương (khuyến nghị cho video Top N)
```
films\
    01 - Olivia de Havilland\    Gone with the Wind (1939).mkv, The Heiress (1949).mkv ...
    02 - Marilyn Monroe\         ...
    07 - Bette Davis\            ...
    _chung\                      newsreel, studio, đám đông: cảnh dùng chung
```
- Trỏ `--movies` vào thư mục **`films`** (thư mục cha).
- Chương "Number 7, Bette Davis…" **chỉ lấy cảnh trong thư mục `07 - Bette Davis`**. Máy nối chương với thư mục
  theo **tên người** trong tiêu đề chương; nếu tiêu đề không có tên thì nối theo **số**.
- Câu nhắc tên ngôi sao khác (ví dụ đoạn tổng kết "Mae West fought…") lấy cảnh từ thư mục của người đó;
  đoạn nhắc nhiều ngôi sao sẽ xen kẽ các thư mục.
- Khi thư mục chương hết cảnh, máy dùng tiếp `_chung` (thư mục bắt đầu bằng `_`); thư mục của người khác chỉ là
  lựa chọn cuối cùng và được in ra màn hình (`folder fallback: ...`) để anh/chị bổ sung phim.
- Phần mở đầu (trước "Number …") không bị khóa: lấy cảnh hợp nhất từ mọi thư mục.

### Ảnh
- Ảnh (`.jpg`, `.png`…) để trong thư mục chương (ví dụ `05 - Kirk Douglas\photos\`) được dùng như **cảnh bù chỗ
  thiếu**: thành clip 3–5 giây có zoom chậm. Footage luôn được ưu tiên; ảnh chỉ thắng khi nó có thứ footage không có
  (ví dụ mặt Dalton Trumbo, phiên điều trần) và **tối đa 10% số clip**.
- Máy biết ai có trong ảnh nhờ file `<tên ảnh>.json` (do lệnh `sources` tạo) hoặc **tên đầy đủ trong tên file**,
  ví dụ `Hedda Hopper 1947.jpg`.
- Ảnh chân dung một người còn được dùng làm **ảnh mẫu**: trong `persons.txt` sẽ hiện gợi ý `# looks like: ...` cho
  các nhóm khuôn mặt giống người đó. Anh/chị vẫn phải tự ghi tên để xác nhận.

### Tự tìm source còn thiếu (lệnh `sources`)
```
run.bat sources --srt kichban.srt --movies "F:\films" --out "F:\project" --llm web
```
(Hoặc bấm đúp `find_sources.bat`.) Kịch bản dạng `.txt` cũng được.
1. AI đọc từng chương và lập danh sách: phim được nhắc + phim gợi ý thêm, sự kiện (phiên điều trần, vụ kiện…),
   người cần ảnh.
2. Máy so với thư mục phim: chương nào đủ footage (**4 phút footage cho mỗi phút lời dẫn**), chương nào thiếu.
3. Máy tìm bản **miễn phí, hợp pháp** trên archive.org (phim, trailer, newsreel Universal) và Wikimedia Commons (ảnh).
4. Kết quả: `sources_needed.md` trong thư mục project, ghi rõ từng phim: ✅ đã có · ⬇️ tải được ·
   ⚠️ có nhưng chưa rõ bản quyền · ❌ anh/chị tự tìm.

Thêm `--fetch` để **tải về luôn** vào đúng thư mục chương (tự đặt tên chuẩn `Tên (Năm)`), giới hạn `--max-gb 20`
mỗi lần chạy. Mỗi file có ghi nguồn và giấy phép trong `_sources.csv` (ảnh CC BY/CC BY-SA cần **ghi công tác giả**
trong mô tả video). File "chưa rõ bản quyền" chỉ tải khi thêm `--allow-unverified` (anh/chị tự kiểm tra).
Máy **không** tải từ YouTube/Google Images. Sau khi tải, chạy `faces` để gắn tên cho phim mới.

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
| `web` (thử nghiệm) | 0 USD | App tự gửi prompt vào **ChatGPT / Gemini / Claude** trên Chrome của anh/chị và tự lấy câu trả lời. Chọn trang bằng `--web-site chatgpt` (hoặc `gemini`, `claude`). Lần đầu chạy `run.bat web-login --web-site claude` để đăng nhập (ChatGPT dùng được cả khi chưa đăng nhập). ⚠️ Điều khoản của các trang này không cho phép tự động hóa: **có rủi ro bị khóa tài khoản**, nên dùng tài khoản phụ. Nếu trang đòi xác minh/captcha, app dừng chờ anh/chị bấm tay. Nếu hết lượt hoặc lỗi giữa chừng, các prompt còn lại chuyển sang chế độ dán tay. |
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
