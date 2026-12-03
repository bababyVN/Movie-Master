import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\Users\Admin\Desktop\Apps\RevoVoice Studio Pro\resources\app")
sys.path.insert(0, r"F:\ai_movie_editor")
from omnivoice import OmniVoice
from movie_editor.memorial import detect_speech_spans, transcribe_whisper_segments
from _synth_all_narrator import ANCHOR_TEXT, ANCHOR_WAV, MODEL_DIR, save_pcm16, split_chunks, trim_chunk_edges

FIXES = {
    ("part_01_batman", 2): (
        "Caine had joked that he was far too old to wear the cape, assuming at seventy that Hollywood had only called with a footnote. "
        "Yet Nolan promised him something infinitely rarer: not a servant handing out teacups, but the surrogate father keeping Bruce Wayne's soul alive. "
        "Instead of playing Alfred Pennyworth as frail aristocracy, Caine reached back to his own youth in the British Army during the nineteen fifties. "
        "He shaped Alfred's calm diction and unyielding posture after a strict British officer he once served under—a quiet warrior who stood beside young men under fire without ever flinching. "
        "Notice what happens when Wayne Manor burns to blackened timbers and Bruce collapses under guilt. Nolan steps back, lets the smoke clear, and hands the entire scene to Caine's voice."
    ),
    ("part_02_interstellar", 4): (
        "When Sir Michael Caine passed away in December twenty twenty-six, his Interstellar co-star Topher Grace shared that exact Dylan Thomas poem in his memory. "
        "One quiet stanza had grown far beyond science fiction: it had become the rhythm through which millions of moviegoers remember an actor who never surrendered gracefully to silence."
    ),
    ("part_03_inception", 2): (
        "Yet off camera, even Caine himself walked straight into Nolan's puzzle box and promptly lost his bearings. "
        "Years later, standing on stage in London at a Film Four Summer Screen event in twenty eighteen, Caine laughed and confessed what happened the morning he first read the Inception script—"
        "revealing the private lifeline Christopher Nolan handed him alone."
    ),
    ("part_04_prestige", 1): (
        "Before dreaming towers, deep space, or Gotham's rooftops, Christopher Nolan and Michael Caine stepped inside a smaller, sharper story about craft and obsession: The Prestige, in two thousand six. "
        "Here, Caine plays John Cutter, the veteran illusion engineer building hidden trapdoors and mirrors backstage while two young rivals tear each other's lives apart for applause. "
        "Cutter is warm, sharp-eyed, and unblinking—the rare elder in the theater who genuinely loves the wonder of an honest trick, yet refuses to mistake spectacle for human decency. "
        "And from the opening frame, Nolan hands the microphone straight to Caine to explain the architecture of every movie they would ever make together."
    ),
    ("part_05_tenet", 2): (
        "Back in twenty twenty, Goodbye, Sir Michael sounded like nothing more than a polite parting line between two spies finishing afternoon lunch. "
        "Today, knowing Tenet quietly marked Sir Michael Caine's final appearance inside Christopher Nolan's cinema, those three ordinary words ache like an unscripted epitaph. "
        "Following Caine's passing at ninety-three, Nolan shared a deeply personal tribute revealing the secret behind their twenty-year partnership: "
        "in eight films and thousands of setups together, Caine had never once asked for a second take. Knowing Michael, Nolan wrote, was simply to bask in the glow of good fortune. "
        "Even years earlier, as retirement crept closer, Caine had gently urged Nolan to go make a film without him—preparing his friend for the day he could no longer step onto the soundstage."
    ),
}

def main():
    model = OmniVoice.from_pretrained(MODEL_DIR, device_map="cuda:0", dtype=torch.float16)
    sr = int(getattr(model, "sampling_rate", 24000))
    manifest_path = Path(r"F:\AME_caine_003\narrator_all_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for (pid, nidx), text in FIXES.items():
        chunks = split_chunks(text, max_words=40)
        pieces = []
        for ci, ch in enumerate(chunks):
            print(f"[FIX {pid} narr_{nidx:02d}.{ci+1}/{len(chunks)}] {ch[:65]}...", flush=True)
            wav_list = model.generate(
                text=ch, language="en", ref_audio=str(ANCHOR_WAV), ref_text=ANCHOR_TEXT, speed=0.98
            )
            pieces.append(trim_chunk_edges(wav_list[0], sr=sr))
            if ci < len(chunks) - 1:
                pieces.append(np.zeros(int(0.32 * sr), dtype=np.float32))
        full_arr = np.concatenate([np.zeros(int(0.10 * sr), dtype=np.float32)] + pieces + [np.zeros(int(0.22 * sr), dtype=np.float32)])
        out_wav = Path(r"F:\AME_caine_003\parts") / pid / "narrator_wavs" / f"narr_{nidx:02d}.wav"
        save_pcm16(out_wav, full_arr, sr=sr)
        spans = detect_speech_spans(out_wav)
        segs = transcribe_whisper_segments(out_wav, model_size="base.en")
        dur_s = len(full_arr) / sr
        for ent in manifest[pid]:
            if ent["narr_idx"] == nidx:
                ent["duration_s"] = round(dur_s, 3)
                ent["speech_spans_ms"] = spans
                ent["whisper_segments"] = segs
                ent["text"] = text
        p_man = out_wav.parent / "narrator_manifest.json"
        p_man.write_text(json.dumps(manifest[pid], indent=2), encoding="utf-8")
        print(f"  -> updated {out_wav.name} ({dur_s:.2f}s):", " | ".join(s["text"] for s in segs), flush=True)

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("FIXES COMPLETE.", flush=True)

if __name__ == "__main__":
    main()
