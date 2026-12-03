# Cinema Tribute Engine & Memorial Documentary Architecture

Tài liệu kỹ thuật & hướng dẫn chuyển giao sang máy khác (branch `feat/cinema-tribute-engine`).

---

## 1. Tổng quan 2 Pipeline Mới trong `movie_editor`

### A. `movie_editor.memorial` — Phim Tài Liệu Tưởng Nhớ (L-Cut / J-Cut + Voiceover)
- Parse & xuất bộ A/B/C (`parse_memorial_script`, `export_abc_outputs`) theo 6 thẻ chuẩn (`[NARRATOR]`, `[MOVIE DIALOGUE INSERT]`, `[ARCHIVE INTERVIEW INSERT]`, `[CINEMATIC PAUSE]`, `[TRANSITION]`).
- **Word-level Film Indexing:** `index_source_transcripts()` & `search_transcripts()` (`faster-whisper`, chạy CPU `int8` ổn định không cần `cublas64_12.dll`).
- **Cross-Scene Audio Mixer:** `assemble_memorial_audio()` tự động gộp liền các clip B-roll chung narrator WAV (không tụt âm giữa vết cắt), gộp liền các đoạn L-Cut/J-Cut chung `audio_source_path`, ducking nhạc 3 trạng thái (`music_narrator_db`, `music_source_db`, `music_pause_db`), khóa mẫu 24kHz chính xác tới từng frame video (`1 frame @ 24fps == 1000 audio samples @ 24kHz`).

### B. `movie_editor.tribute` — Cinema Tribute Engine (Kịch bản B: 0% Narrator AI, Beat-Sync + Match-Cut + CapCut Stems)
1. **Beat & Onset Engine:**
   - `compose_multi_song_score(tracks, out_wav)`: chuẩn hóa `-18 LUFS`, crossfade giữa các hồi (*Act 1 -> Act 2 -> Act 3*) và hỗ trợ `pre_drop_breath_ms` (khoảng lặng ngắt nhạc đột ngột trước cú *drop*).
   - `analyze_music_beats(audio_path)`: phân tích spectral flux đa dải + sub-bass (`25–160 Hz`) bằng `scipy.signal`, trích xuất `tempo_bpm`, `beat_times_ms`, `downbeats_ms`, `drop_times_ms`, `energy_curve`.
   - `quantize_cuts_to_beats(cuts_ms, beats_ms)`: khóa mốc chuyển cảnh vào đúng beat gần nhất trên lưới frame.
2. **Shot & Motion Indexer (PySceneDetect + OpenCV):**
   - `index_film_shots(media_paths, cache_dir, transcript_dir=...)`: tách từng cú máy đơn (`ContentDetector`), đo độ sáng `mean_luma`, hướng/cường độ chuyển động optical flow (`motion_score`, `motion_dir`), khuôn mặt (`lip_flap_risk`) và độ phân giải gốc (`width`, `height`).
   - `match_broll_to_beat_slots(..., min_width=1920, avoid_lip_flap=True)`: **luôn lọc tối thiểu chuẩn Full HD (`>= 1920px`)**, tránh lặp cảnh, né khung hình tối và né mấp máy miệng lệch thoại.
3. **Unified Cinema Color Grading & Scope Matte:**
   - `apply_cinema_look(in_mp4, out_mp4, look=..., scope_239=True, grain=...)` với các preset trong `CINEMA_LOOKS`: `nolan_imax`, `teal_amber`, `noir_slate`.
4. **CapCut PC Open Timeline Export Pack:**
   - `assemble_tribute_stems()` + `export_capcut_pack()` xuất ra thư mục hoàn chỉnh để chỉnh nốt ~15% cuối trong **CapCut PC**:
     - `video_clips/`: từng clip đã chỉnh màu & đánh số `0001_...mp4`
     - `audio_stems/`: `01_stem_dialogue.wav`, `02_stem_music.wav`, `03_stem_sfx.wav` cùng độ dài chính xác từng mẫu tại `00:00:00`
     - `capcut_edl.json`, `CAPCUT_IMPORT_GUIDE.md`, `tribute_preview_85pct.mp4`.

---

## 2. Quy tắc Bắt Buộc Khi Dựng Dự Án Mới
1. **Đầu vào tối thiểu Full HD (`width >= 1920px`):** Khi tải bằng `yt-dlp`, ép format `bestvideo[width>=1920]+bestaudio/best[width>=1920]`. Tuyệt đối không dùng clip `720p` hay `546p` cho video thành phẩm.
2. **Không bao giờ tin `.vtt` tải rời từ tìm kiếm khác:** Chỉ dùng `.transcript.json` sinh trực tiếp từ chính file `.mp4` nguồn qua `index_source_transcripts()`.
3. **Zero Lip-Flap & Zero Corner Image Overlay:** Không đặt cảnh nhân vật đang mấp máy miệng dưới giọng Narrator hoặc giọng L-Cut từ cảnh khác; không chèn ảnh góc thừa.
4. **Phụ đề đúng khoảng lặng:** Không đặt phụ đề lên đoạn `[CINEMATIC PAUSE]`; mọi mốc phụ đề phải tính từ Whisper timestamps thực tế.
5. **Audit thị giác bằng Contact Sheet:** Luôn trích bảng khung hình trước khi ghép bản final để loại bỏ end-card (Movieclips, Paramount, Film4), sub cứng hoặc lỗi nén.

---

## 3. Cài đặt trên máy mới (Windows)
```powershell
git clone -b feat/cinema-tribute-engine https://github.com/bababyVN/Movies-Master.git ai_movie_editor
cd ai_movie_editor
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e ".[dev,ai]"
.venv\Scripts\python.exe -m pytest -q -m "not ai"
```
*Lưu ý thêm:*
- Cần `ffmpeg` và `ffprobe` trong `PATH` (hoặc đặt trong thư mục dự án).
- Nếu dùng lại giọng đọc OmniVoice, cài **RevoVoice Studio Pro** hoặc mô hình OmniVoice trên GPU CUDA (`cuda:0`, float16) và gọi qua anchor speaker để giữ đồng nhất giọng.
