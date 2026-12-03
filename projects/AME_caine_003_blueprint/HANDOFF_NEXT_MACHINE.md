# Handoff Sang Máy Khác — Project AME_caine_003 & Cinema Tribute Engine (Kịch bản B)

## 1. Trạng thái hiện tại (đã xong ở máy trước)
- **Branch GitHub:** `feat/cinema-tribute-engine` trên repo `https://github.com/bababyVN/Movies-Master.git`.
- **Core Engine (`F:\ai_movie_editor`):**
  - Đã hoàn thiện `movie_editor/memorial.py` và `movie_editor/tribute.py` + `tests/test_memorial.py` + `tests/test_tribute.py` (**540 unit/media tests pass**).
  - Đã bật cơ chế kiểm soát phân giải **`min_width=1920`** (tối thiểu Full HD) trong `match_broll_to_beat_slots()` và lưu `width/height` vào `*.shots.json`.
- **Những gì được đưa vào `projects/AME_caine_003_blueprint/` (nhẹ ~1.1 MB, không chứa video/audio nặng):**
  - Tài liệu & kịch bản: `PROJECT_SPEC.json`, `PROJECT_ARCHITECTURE.md`, `OUTLINE_GGFAMOUS_003.md`, `SOURCE_CHECKLIST.md`, `ALL_7_PARTS_MASTER_A.md`, `ALL_7_PARTS_CLEAN_NARRATOR_B.txt`
  - Phụ đề & Metadata: `master_subtitles_vi.srt` (123 cues cho bản Memorial 17 phút), `ALL_SPOKEN_CUES_ENGLISH.txt`, `parts_timeline_summary.json`, `beat_analysis.json`, `capcut_edl_fhd.json`
  - Bộ transcript Whisper gốc của 20 nguồn phim/phỏng vấn: `transcripts/*.transcript.json`
  - Toàn bộ script Python tái tạo & dựng PoC: `scripts/*.py` (`_write_final_scripts.py`, `_build_all_timelines.py`, `_build_vi_subtitles.py`, `_render_all_7_parts.py`, `_concat_and_finalize.py`, `_build_tribute_fhd.py`...).

*(Các file video/audio gốc dung lượng lớn tại `F:\AME_caine_003\` không đẩy lên GitHub. Nếu muốn dựng lại đúng project Caine trên máy mới hoặc bắt đầu project Tribute mới theo Kịch bản B, chỉ cần cấp nguồn phim sạch `>= 1920px` + 3 track nhạc theo `SOURCE_CHECKLIST.md`.)*

---

## 2. Prompt Gợi Ý Mở Đầu Khi Sang Antigravity Ở Máy Mới
Bạn chỉ cần mở workspace `ai_movie_editor` (trên nhánh `feat/cinema-tribute-engine`) và nhắn với Antigravity:

> Hãy đọc `SKILL.md`, `docs/CINEMA_TRIBUTE_ENGINE.md` và `projects/AME_caine_003_blueprint/HANDOFF_NEXT_MACHINE.md` để nắm toàn bộ kiến trúc `movie_editor.memorial` và `movie_editor.tribute`. Tôi muốn tiếp tục làm project mới theo **Kịch bản B (Cinema Tribute Engine: 0% Narrator AI, 3 bài nhạc build-up, Beat-Sync, Shot Indexer chuẩn tối thiểu Full HD >= 1920px, xuất CapCut PC 3 audio stems + clip màu đồng nhất)** với chủ đề mới là: `[TÊN PHIM / NHÂN VẬT MỚI CỦA BẠN]`.
