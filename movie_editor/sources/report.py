"""sources_needed.md: what each chapter has, what it still needs, and what was found / downloaded."""
from __future__ import annotations

from pathlib import Path

from .fetch import FolderStock, Found, film_location
from .research import ChapterNeeds

FOOTAGE_PER_MINUTE = 4  # minutes of the chapter's footage per minute of narration (no repeats, enough choice)


def _min(ms: int) -> str:
    return f"{ms / 60000:.1f}"


def write_report(needs: list[ChapterNeeds], stock: dict[str, FolderStock], found: dict[str, list[Found]],
                 path: Path, downloaded: bool) -> None:
    lines = ["# Danh sách source cần tìm", "",
             f"Quy tắc: mỗi phút lời dẫn cần khoảng **{FOOTAGE_PER_MINUTE} phút footage** của chương đó. "
             "Ảnh chỉ bù chỗ thiếu (tối đa 10% số clip).", "",
             "| Chương | Thư mục | Lời dẫn (phút) | Footage cần | Đang có | Ảnh | Tình trạng |",
             "|---|---|---|---|---|---|---|"]
    for n in needs:
        s = stock.get(n.folder, FolderStock())
        need_ms = n.narration_ms * FOOTAGE_PER_MINUTE
        state = "✅ đủ" if s.video_ms >= need_ms else ("⚠️ thiếu" if s.video_ms >= need_ms / 3 else "❌ thiếu nhiều")
        lines.append(f"| {n.label} {n.star or n.title[:30]} | `{n.folder}` | {_min(n.narration_ms)} | {_min(need_ms)} "
                     f"| {_min(s.video_ms)} | {s.photos} | {state} |")
    lines.append("")
    for n in needs:
        items = found.get(n.label, [])
        lines += [f"## {n.label} — {n.title}", "", f"Thư mục: `{n.folder}`", ""]
        if n.films:
            lines.append("**Phim**")
            lines.append("")
            for film in n.films:
                where = film_location(film, stock)
                mark = "(được nhắc trong lời dẫn)" if film.named else "(gợi ý thêm)"
                hits = [f for f in items if f.need == film.label]
                if where is not None:
                    lines.append(f"- ✅ {film.label} {mark}: đã có" + (f" (ở `{where}`)" if where != n.folder else ""))
                    continue
                if not hits:
                    lines.append(f"- ❌ {film.label} {mark}: không có bản miễn phí, **anh/chị tự tìm bản sạch**")
                for f in hits:
                    lines.append("- " + _item_line(f, downloaded))
            lines.append("")
        events = [f for f in items if f.kind == "newsreel"]
        if n.events:
            lines += ["**Sự kiện (newsreel)**", ""]
            for e in n.events:
                hits = [f for f in events if f.need == e.what]
                year = f" ({e.year})" if e.year else ""
                if not hits:
                    lines.append(f"- ❌ {e.what}{year}: không thấy newsreel miễn phí, dùng ảnh")
                for f in hits:
                    lines.append(f"- {e.what}{year}: " + _item_line(f, downloaded))
            lines.append("")
        photos = [f for f in items if f.kind == "photo"]
        if photos:
            got = sum(1 for f in photos if f.file)
            lines += [f"**Ảnh** ({len(photos)} tìm thấy" + (f", {got} đã tải" if downloaded else "") + ")", ""]
            for f in photos[:40]:
                who = f" — {', '.join(f.persons)}" if f.persons else ""
                lines.append(f"- [{f.title}]({f.page_url}) · {f.licence}{who}" + (" · ✅" if f.file else ""))
            lines.append("")
    lines += ["---", "Ghi công tác giả cho ảnh CC BY / CC BY-SA: xem cột `author` trong `_sources.csv` ở thư mục phim "
              "và ghi vào phần mô tả video."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _item_line(f: Found, downloaded: bool) -> str:
    label = {"film": "phim", "trailer": "trailer", "newsreel": "newsreel"}.get(f.kind, f.kind)
    if f.file:
        return f"✅ {label} đã tải: `{f.file}` ({f.licence})"
    if f.status == "ok":
        return f"⬇️ {label} miễn phí: [{f.title}]({f.page_url}) ({f.licence})" + ("" if downloaded else " — chạy với `--fetch` để tải")
    return (f"⚠️ {label} có trên archive.org nhưng **chưa rõ bản quyền**: [{f.title}]({f.page_url}). "
            "Kiểm tra rồi tải tay, hoặc chạy với `--allow-unverified`")
