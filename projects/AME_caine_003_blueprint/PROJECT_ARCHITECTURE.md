# KIẾN TRÚC SIÊU DỰ ÁN #003 — SIR MICHAEL CAINE (`CROSS-SCENE L-CUT / J-CUT` MEMORIAL DOCUMENTARY)

## Tầm nhìn dựng phim (*Cinematic Emotional Storytelling*)
Thay vì cắt phim theo công thức 1-1 ("cảnh nào tiếng nấy"), kiến trúc mới cho phép **lấy giọng nói thật của Sir Michael Caine ở Cảnh A (hoặc Phỏng vấn B) chạy liên hoàn thành mạch truyện, đồng thời phần HÌNH phía trên cắt ghép đa cảnh qua nhiều bộ phim (*Interstellar → Batman → Inception → Prestige → Tenet*)**, kết hợp **J-Cut** (tiếng cất lên trước khi cảnh đổi), **L-Cut** (cảnh đã chuyển sang phim/khoảnh khắc khác nhưng giọng vẫn ngân vang), **SFX chuyển nhịp** và **Nhạc Build-up điện ảnh**.

---

## Kiến trúc 4 Giai đoạn đã tích hợp vào `ai_movie_editor`

### Giai đoạn 1 — Kho Nguồn & Transcript Toàn Phim (`sources_master/`)
- Tập hợp bản phim sạch & phỏng vấn chính thức vào kho theo 5 chương + Interview:
  - `sources_master/01_batman/` (*Batman Begins*, *The Dark Knight*, *The Dark Knight Rises*)
  - `sources_master/02_interstellar/` (*Interstellar*)
  - `sources_master/03_inception/` (*Inception* + Q&A *Film4 Summer Screen 2018*)
  - `sources_master/04_prestige/` (*The Prestige* + chia sẻ Hugh Jackman / Nolan)
  - `sources_master/05_tenet/` (*Tenet* + phỏng vấn chia tay)
- Chạy `index_source_transcripts()` (`faster-whisper`) **1 lần duy nhất** để sinh toàn bộ `*.transcript.json` có word-level timestamps (`±20ms`).
- Dùng `search_transcripts()` tìm chính xác từng câu thoại đắt giá xuyên suốt cả 5 bộ phim (*"fall"*, *"gentle"*, *"dream"*, *"prestige"*, *"goodbye"*...) để biên tập thành **Dialogue Mosaic**.

### Giai đoạn 2 — Dựng Kịch bản Thoại Liên Hoàn (`L-Cut` / `J-Cut` + `A/B/C`)
- Từ [OUTLINE_GGFAMOUS_003.md](file:///F:/AME_caine_003/scripts/OUTLINE_GGFAMOUS_003.md), mỗi phân đoạn có thể khai báo tách rời giữa Hình và Tiếng qua `TimelineClip`:
  - `source_path` + `source_start_ms` → **Kênh Hình** (chỉ dùng cảnh sạch không mấp máy miệng ngược lời khi làm L-Cut/J-Cut).
  - `audio_source_path` + `audio_source_start_ms` → **Kênh Tiếng** (lấy giọng thoại gốc từ bất kỳ cảnh/phỏng vấn nào khác trong kho).
- Hỗ trợ nối liên tục không ngắt hơi (`assemble_memorial_audio` tự gộp chuỗi L-Cut liên tiếp cùng nguồn âm thanh trước khi `loudnorm`).

### Giai đoạn 3 — Khớp Visual Montage & Kiểm định Contact Sheet
- Áp dụng **Contact Sheet Audit** theo từng chương `part_00`..`part_06` giống `HBT_004` để loại bỏ 100% cảnh mấp máy miệng lệch khẩu hình, chữ đè, viền dọc, watermark.
- Giữ quy tắc `+150ms` reaction delay cho cuts B-roll, **không chèn ảnh đè góc**.

### Giai đoạn 4 — Mix 4 Lớp Âm Thanh & Phụ Đề Từ Transcript Thật
1. **Narrator Voice** (OmniVoice sạch, không clone Michael Caine để giữ tương phản và an toàn chính sách).
2. **Movie & Interview Audio** (`loudnorm I=-16 LUFS`, L-Cut/J-Cut xuyên cảnh mượt).
3. **Cinematic Score + SFX Transitions** (*On the Nature of Daylight*, *Dear Bruce*, nhạc build-up bản quyền sạch + riser/boom đúng chuyển chương, tự động lùi `-40 dB` dưới thoại gốc và dâng `-13.5 dB` ở `[CINEMATIC PAUSE]`).
4. **Whisper-verified Subtitles:** Sinh phụ đề trực tiếp từ audio tổng thực tế (không dùng `.vtt` tải ngoài).
