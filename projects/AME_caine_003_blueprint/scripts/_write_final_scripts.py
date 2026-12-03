from pathlib import Path
import sys

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.memorial import parse_memorial_script, export_abc_outputs

SCRIPTS = {
    "part_00_hook": """[MOVIE DIALOGUE INSERT]
Movie Title: Interstellar (2014)
Scene Description: Slow fade-in from black onto deep-space Endurance docking frames as Sir Michael Caine's voice echoes over silent cosmos, J-cutting softly from dark atmosphere.
Character: Professor John Brand
Dialogue Context: "Do not go gentle into that good night. Old age should burn and rave at close of day; Rage, rage against the dying of the light."
Suggested Duration: 14.5 seconds
Emotional Purpose: Haunting, reverent opening hook anchoring Caine's unmistakable vocal gravity.
Storytelling Purpose: Open directly with Sir Michael Caine's own voice before a single narrator word is spoken.
Source Or Timecode If Verified: interstellar_dylan_thomas.mp4 (00:32.80 - 00:47.40)

[CINEMATIC PAUSE]
Visual Direction: Hold silently on Endurance drifting past Earth's blue horizon, then glide into a crisp cross-dissolve mosaic across Gotham's smoke, Paris streets, and London stagecraft; zero subtitles.
Suggested Duration: 4.5 seconds
Audio Direction: On the Nature of Daylight swells warmly (-13.5 dB), anchored by a soft sub-bass transition boom.
Emotional Purpose: Give the poetry space to linger in the viewer's chest.

[NARRATOR]
For nearly twenty years inside Christopher Nolan's cinema, Sir Michael Caine was rarely the face centered on the poster, nor the hero wielding the spotlight. Yet time and again, he was the quiet heartbeat holding those impossible worlds together.

[NARRATOR RESUMES]
Whether guiding a broken billionaire out of ashes, launching humanity toward the stars, or standing silently inside a sunlit dream, a single glance from Caine carried more weight than an hour of exposition. Now, following his passing at ninety-three, five unforgettable stories reveal why his voice will never leave us.

[TRANSITION]
Sub-bass riser and warm piano swell into #5 BATMAN — THE MAN BEHIND THE HERO.
""",

    "part_01_batman": """[NARRATOR]
Every superhero myth needs spectacle: armored silhouettes, collapsing bridges, and villains pushing an entire city toward chaos. Yet Christopher Nolan understood from day one that Batman Begins would feel weightless unless one voice inside Wayne Manor sounded undeniably real. When Nolan finished the screenplay, he did not send it through a studio courier or wait on an agency call. On a quiet Sunday morning, he drove out unannounced to Michael Caine's countryside home, rang the doorbell, and waited in the kitchen while Caine turned every page.

[ARCHIVE INTERVIEW INSERT]
Interview Subject: Sir Michael Caine
Interview Context: Caine recounting Nolan arriving unannounced at his door on Sunday morning ("I'm making a movie... Batman Begins. I thought I'm too old to be Batman"), L-cut across Nolan & young archival Caine frames so mouth and frame never clash awkwardly.
Verified Source: caine_nolan_batman_interview.mp4 (00:39.30 - 01:17.00 / clean cut window)
Suggested Duration: 28 seconds
Information Or Emotion Provided: Warm British humor transforming into genuine gratitude for the role that revitalized his seventies.

[NARRATOR RESUMES]
Caine had joked that he was far too old to wear the cape, assuming at seventy that Hollywood had only called with a footnote. Yet Nolan promised him something infinitely rarer: not a servant handing out teacups, but the surrogate father keeping Bruce Wayne's soul alive. Instead of playing Alfred Pennyworth as frail aristocracy, Caine reached back to his own youth in the British Army during the 1950s. He shaped Alfred's calm diction and unyielding posture after an army sergeant he once served under—a quiet warrior who stood beside young men under fire without ever flinching. Notice what happens when Wayne Manor burns to blackened timbers and Bruce collapses under guilt. Nolan steps back, lets the smoke clear, and hands the entire scene to Caine's voice.

[MOVIE DIALOGUE INSERT]
Movie Title: Batman Begins (2005)
Scene Description: Burning Wayne Manor rubble; Alfred kneels beside Bruce, then L-cuts seamlessly onto embers and quiet gazes.
Character: Alfred Pennyworth & Bruce Wayne
Dialogue Context: "Why do we fall, sir? So that we can learn to pick ourselves up."
Suggested Duration: 8 seconds
Emotional Purpose: Grounded fatherly courage in Bruce's darkest hour.
Storytelling Purpose: Deliver the trilogy's defining moral thesis cleanly.
Source Or Timecode If Verified: batman_why_we_fall.mp4 (00:23.85 - 00:31.60)

[CINEMATIC PAUSE]
Visual Direction: Hold silently on Bruce looking up through soot and tears toward Alfred; no subtitles.
Suggested Duration: 2.5 seconds
Audio Direction: Dear Bruce piano score blooms gently beneath room atmosphere.
Emotional Purpose: Let the unspoken love register before the final word.

[MOVIE DIALOGUE INSERT]
Movie Title: Batman Begins (2005)
Scene Description: Intimate close exchange closing the ashes scene.
Character: Bruce Wayne & Alfred Pennyworth
Dialogue Context: "You still haven't given up on me?" / "Never."
Suggested Duration: 6 seconds
Emotional Purpose: Unbreakable paternal devotion.
Storytelling Purpose: Seal the bond before testing it in The Dark Knight and The Dark Knight Rises.
Source Or Timecode If Verified: batman_why_we_fall.mp4 (00:34.05 - 00:39.80)

[NARRATOR RESUMES]
In 2008's The Dark Knight, Nolan trusted Caine with an even harder truth. As Gotham spirals under a villain nobody can bargain with, it is Alfred—over quiet morning coffee—who steps past Bruce's obsession with a haunting parable from his own past, reminding us that some forces of chaos simply cannot be reasoned with.

[MOVIE DIALOGUE INSERT]
Movie Title: The Dark Knight (2008)
Scene Description: Alfred shares the Burma tangerine story over morning light, ending cleanly on his quiet warning.
Character: Alfred Pennyworth
Dialogue Context: "Some men aren't looking for anything logical... Some men just want to watch the world burn."
Suggested Duration: 16 seconds
Emotional Purpose: Chilling wisdom rooted in Caine's velvet delivery.
Storytelling Purpose: Show Alfred as Gotham's quiet philosopher, not just caretaker.
Source Or Timecode If Verified: tdk_tangerine_alfred.mp4 (00:64.50 - 00:80.80)

[NARRATOR RESUMES]
Four years later in The Dark Knight Rises, that same love forces Alfred to commit the bravest act of all: walking away. Watching Bruce prepare to march back into battle on a broken body, the man who promised never to abandon him refuses to enable his death.

[MOVIE DIALOGUE INSERT]
Movie Title: The Dark Knight Rises (2012)
Scene Description: Painful confrontation in Wayne Manor hallway as Alfred chooses truth over blind obedience, finishing with their quiet farewell.
Character: Alfred Pennyworth & Bruce Wayne
Dialogue Context: "I've sewn you up, I've set your bones, but I won't bury you. I've buried enough members of the Wayne family... Goodbye, Alfred."
Suggested Duration: 24 seconds
Emotional Purpose: Shattering heartbreak beneath immaculate dignity.
Storytelling Purpose: Reverse the "Never" promise with love painful enough to walk out the door.
Source Or Timecode If Verified: tdkr_alfred_leaves_bruce.mp4 (verified spans)

[CINEMATIC PAUSE]
Visual Direction: Hold silently on Alfred weeping before Thomas and Martha Wayne's stone graves, slowly shifting toward warm afternoon sunlight.
Suggested Duration: 5.5 seconds
Audio Direction: Dear Bruce strings crest gently (-14 dB) with ambient air.
Emotional Purpose: Carry grief straight into redemption.

[NARRATOR RESUMES]
Caine never once begged the camera for pity. Whether standing broken before Thomas and Martha Wayne's headstones, or spotting Bruce across a sunlit cafe table on the banks of the Arno in Florence, his genius lived entirely in restraint. No triumphal speech—only a quiet nod, a glass raised in peace, and the grace of a father whose long watch had finally ended.

[MOVIE DIALOGUE INSERT]
Movie Title: The Dark Knight Rises (2012)
Scene Description: Florence cafe ending reaction shot of Alfred noticing Bruce and Selina, nodding quietly before standing.
Character: Alfred Pennyworth
Dialogue Context: Silent recognition across sunlit Florence cafe tables accompanied only by score.
Suggested Duration: 12 seconds
Emotional Purpose: Warm, deeply earned closure closing the trilogy arc.
Storytelling Purpose: Resolve Alfred's private fantasy with visual perfection.
Source Or Timecode If Verified: tdkr_florence_cafe_ending.mp4

[TRANSITION]
Warm piano trails off into deep orbital resonance for #4 INTERSTELLAR.
""",

    "part_02_interstellar": """[NARRATOR]
If Alfred spent three films guarding a single man's conscience, Christopher Nolan asked Michael Caine to carry an infinitely heavier burden in 2014. In Interstellar, Earth is slowly suffocating beneath blight and choking walls of dust. Caine plays Professor John Brand, the brilliant physicist leading NASA underground—the grandfatherly architect promising humanity a future among distant stars. Watch how Nolan introduces Brand's grand urgency: before Cooper ever climbs toward orbit, Caine frames humanity's extinction not with panic, but with cold, heartbreaking clarity.

[MOVIE DIALOGUE INSERT]
Movie Title: Interstellar (2014)
Scene Description: Secret NASA briefing room; Professor Brand explains why blight will suffocate Earth's atmosphere and why Endurance is humanity's final expedition.
Character: Professor John Brand & Cooper
Dialogue Context: "We're not meant to save the world, we're meant to leave it... Endurance, our final expedition."
Suggested Duration: 24 seconds
Emotional Purpose: Scientific gravitas turning existential tragedy into quiet resolve.
Storytelling Purpose: Anchor audiences in Brand's noble illusion before revealing its tragic cost.
Source Or Timecode If Verified: interstellar_brand_plan_a.mp4 (00:189.80 - 00:212.80 / trimmed)

[NARRATOR RESUMES]
To bind those astronauts together across unimaginable distance, Nolan reached back to Dylan Thomas's 1947 poem, "Do Not Go Gentle into That Good Night." Most actors might thunder those verses over roaring rocket engines. Caine does the exact opposite. Listen closely as his voice threads across launch pads, spinning rings over Saturn, and empty silence—measured, weary, as if begging time itself to hold on.

[MOVIE DIALOGUE INSERT]
Movie Title: Interstellar (2014)
Scene Description: L-Cut vocal montage: Brand sends Amelia off ("Give my regards to Dr. Mann... We'll be waiting for you"), then recites the poem seamlessly across Endurance drifting beside Saturn's rings.
Character: Professor John Brand
Dialogue Context: "Do not go gentle into that good night... Though wise men at their end know dark is right... Rage, rage against the dying of the light."
Suggested Duration: 31 seconds
Emotional Purpose: Awe, human fragility, and cosmic loneliness.
Storytelling Purpose: Showcase Caine's hypnotic voice carrying cross-scene space montage via L-Cut.
Source Or Timecode If Verified: interstellar_dylan_thomas.mp4 (00:32.80 - 00:64.20)

[CINEMATIC PAUSE]
Visual Direction: Hold silently on Endurance gliding minuscule beneath towering illuminated Saturn rings; zero subtitles.
Suggested Duration: 4.5 seconds
Audio Direction: Interstellar organ swells gently then recedes into quiet hospital stillness.
Emotional Purpose: Let cosmic grandeur dissolve into intimate devastation.

[NARRATOR RESUMES]
Yet what makes Professor Brand so haunting is not triumph—it is remorse. For decades, Brand knew his gravity equation could never be solved from Earth without impossible data trapped inside a black hole. He sent his own daughter out into empty space knowing she would never return, chasing a rescue mission he privately understood could never happen. When his frail body finally gives out on a hospital bed beside Murph, Caine strips away every layer of academic stature until nothing remains except an old man begging for absolution.

[MOVIE DIALOGUE INSERT]
Movie Title: Interstellar (2014)
Scene Description: Dying Professor Brand whispers his confession to Murph ("I lied... Forgive me... There's nothing to forgive") before slipping into silence.
Character: Professor John Brand & Murph
Dialogue Context: Brand's trembling bedside confession and quiet final lines.
Suggested Duration: 26 seconds
Emotional Purpose: Raw moral reckoning and devastating tenderness.
Storytelling Purpose: Contrast the confident NASA scientist with the broken father beneath the lie.
Source Or Timecode If Verified: interstellar_brand_confession.mp4 (00:52.50 - 00:79.50 / exact Whisper verified)

[CINEMATIC PAUSE]
Visual Direction: Hold silently on Murph staring numbly across the quiet room as golden dust settles; zero subtitles.
Suggested Duration: 6.5 seconds
Audio Direction: On the Nature of Daylight returns delicately (-13.5 dB).
Emotional Purpose: Allow viewers to grieve alongside Murph before returning to Caine's real-life legacy.

[NARRATOR RESUMES]
When Sir Michael Caine passed away in December 2026, his Interstellar co-star Topher Grace shared that exact Dylan Thomas poem in his memory. One quiet stanza had grown far beyond science fiction: it had become the rhythm through which millions of moviegoers remember an actor who never surrendered gracefully to silence.

[TRANSITION]
Gentle sub-bass pulse dissolving into Parisian stone and clockwork chimes for #3 INCEPTION.
""",

    "part_03_inception": """[NARRATOR]
Not every iconic Michael Caine moment inside Christopher Nolan's filmography relies on tears or cosmic sacrifice. Sometimes his greatest contribution was crisp, grounded clarity—plus one quiet detail behind the scenes that settled a decade of heated debate. In 2010's Inception, Caine plays Professor Stephen Miles, Dom Cobb's longtime mentor and father-in-law, a calm academic tethered firmly to waking life while everyone else dives headlong into folding architecture inside dreams.

[MOVIE DIALOGUE INSERT]
Movie Title: Inception (2010)
Scene Description: Miles and Cobb walk past Paris bookstalls and workshop steps as Miles challenges Cobb to return home, J-cut onto Ariadne's folding Paris streets.
Character: Professor Stephen Miles & Dom Cobb
Dialogue Context: "Come back to reality, Dom... Those kids, your grandchildren, they're waiting for their father to come back home."
Suggested Duration: 24 seconds
Emotional Purpose: Intellectual warmth sharpening into urgent family truth.
Storytelling Purpose: Establish Miles as the living embodiment of "reality" inside Inception.
Source Or Timecode If Verified: inception_miles_cobb_paris.mp4 (verified timestamps)

[NARRATOR RESUMES]
Yet off camera, even Caine himself walked straight into Nolan's puzzle box and promptly lost his bearings. Years later, standing on stage in London at a Film4 Summer Screen screening in 2018, Caine laughed and confessed what happened the morning he first read the Inception script—revealing the private lifeline Christopher Nolan handed him alone.

[ARCHIVE INTERVIEW INSERT]
Interview Subject: Sir Michael Caine
Interview Context: August 2018 Film4 Q&A in London ("When I got the script of Inception I was a bit puzzled... If I'm in it, it's reality; if I'm not in it, it's a dream"), seamlessly L-cut across Inception airport arrivals & sunlit California courtyard footage!
Verified Source: caine_inception_qa_2018.mp4 (00:67.00 - 00:96.40, before 105s end-card)
Suggested Duration: 28 seconds
Information Or Emotion Provided: Caine's infectious wit delivering the most famous clue in modern cinema.

[CINEMATIC PAUSE]
Visual Direction: Transition quietly into Inception's sunlit doorway while Time pulses underneath; Cobb sets the silver top spinning on polished oak.
Suggested Duration: 4.5 seconds
Audio Direction: Time (Inception) swells with deliberate patience.
Emotional Purpose: Build breathless recognition right as viewers spot who is standing in the garden.

[NARRATOR RESUMES]
Pause for a second and realize what that secret instruction changes in Inception's final ninety seconds. For over a decade, audiences stared at the spinning metal top on Cobb's wooden table, debating whether it would wobble cleanly off-screen or keep spinning forever inside limbo. Yet standing right there at Los Angeles customs—and waiting silently beside Cobb's two children in the garden sun—is Michael Caine as Stephen Miles. By Christopher Nolan's own explicit rule to his friend, Caine's calm presence on screen carried only one verdict: Dom Cobb was finally home.

[MOVIE DIALOGUE INSERT]
Movie Title: Inception (2010)
Scene Description: Emotional airport welcome ("Welcome home, Mr. Cobb") cutting gently into the sunlit garden reunion while the spinning top wobbles peacefully beside the glass doorway.
Character: Immigration Officer, Professor Stephen Miles & Dom Cobb
Dialogue Context: "Welcome home, Mr. Cobb." / Family reunion in bright afternoon light.
Suggested Duration: 16 seconds
Emotional Purpose: Earned relief, mystery softened into human warmth.
Storytelling Purpose: Deliver the Cinema Secrets reveal directly on screen.
Source Or Timecode If Verified: inception_ending_airport_home.mp4 (138.00 - 154.00 / 208.00 - 224.00 cleanly cut)

[CINEMATIC PAUSE]
Visual Direction: Hold cleanly on the wobbling silver top in warm wood light, fading out on the final wobble cut.
Suggested Duration: 4.5 seconds
Audio Direction: Single piano note decays gracefully before rising stage craft tone.
Emotional Purpose: Punctuate the mystery before turning behind the magician's curtain.

[TRANSITION]
Curtain pull shimmer sliding into Victorian gaslight for #2 THE PRESTIGE.
""",

    "part_04_prestige": """[NARRATOR]
Before dreaming towers, deep space, or Gotham's rooftops, Christopher Nolan and Michael Caine stepped inside a smaller, sharper story about craft and obsession: The Prestige, in 2006. Here, Caine plays John Cutter, the veteran illusion engineer building trapdoors and mirrors backstage while two young rivals tear each other's lives apart for applause. Cutter is warm, sharp-eyed, and unblinking—the rare elder in the theater who genuinely loves the wonder of an honest trick, yet refuses to mistake spectacle for human decency. And from the opening frame, Nolan hands the microphone straight to Caine to explain the architecture of every movie they would ever make together.

[MOVIE DIALOGUE INSERT]
Movie Title: The Prestige (2006)
Scene Description: L-Cut vocal performance: Cutter explains the three acts of every magic trick ("The Pledge... The Turn... The Prestige") over workshop gear, turning blades, and Victorian stage lights.
Character: John Cutter
Dialogue Context: "Every great magic trick consists of three parts or acts... You want to be fooled... That's why every magic trick has a third act, the hardest part, the part we call the prestige."
Suggested Duration: 30 seconds
Emotional Purpose: Theatrical enchantment mixed with understated warning.
Storytelling Purpose: Highlight Caine's hypnotic command as storyteller-in-chief.
Source Or Timecode If Verified: prestige_three_acts_cutter.mp4 (00:00.00 - 00:14.00 + 00:85.80 - 00:124.00 clean edit)

[CINEMATIC PAUSE]
Visual Direction: Hold silently on Cutter's knowing half-smile beneath warm tungsten stage lamps.
Suggested Duration: 4 seconds
Audio Direction: Soft introspective strings breathing under ambient air.
Emotional Purpose: Offer a warm, affectionate pause before the tragic moral reflection.

[NARRATOR RESUMES]
Sharing a stage with Michael Caine left a lifelong mark on every younger actor fortunate enough to catch his eye between takes. Remembering him in December 2026, The Prestige co-star Hugh Jackman admitted that standing opposite Caine meant fighting simply to stay inside your own character—because watching how effortlessly Caine listened, reacted, and commanded every syllable could disarm even seasoned performers. When tragedy finally closes in on Angier's madness, it is Cutter who speaks the bitter truth.

[MOVIE DIALOGUE INSERT]
Movie Title: The Prestige (2006)
Scene Description: Backstage confrontation: Cutter looks squarely at Angier's obsession without blinking.
Character: John Cutter
Dialogue Context: "You went halfway around the world, spent a fortune, did terrible things... all for nothing."
Suggested Duration: 18 seconds
Emotional Purpose: Quiet heartbreak from a craftsman watching brilliance burn itself out.
Storytelling Purpose: Underline Caine's moral clarity across every Nolan collaboration.
Source Or Timecode If Verified: prestige_cutter_angier_talk.mp4 (00:75.50 - 00:96.00)

[CINEMATIC PAUSE]
Visual Direction: Hold on dimming gaslight bulbs sliding gently into shadow.
Suggested Duration: 4 seconds
Audio Direction: Low pulse dissolves cleanly toward London club oak.
Emotional Purpose: Prepare the emotional space for Caine's final bow.

[TRANSITION]
Low rhythmic chord climbing cleanly into #1 TENET — GOODBYE, SIR MICHAEL.
""",

    "part_05_tenet": """[NARRATOR]
Eight films. Nearly two full decades. Across almost every major chapter of Christopher Nolan's career since 2005, audiences grew used to one quiet certainty: sooner or later, Sir Michael Caine would step into frame, adjust his cufflinks, and steady the entire room. When Tenet arrived in 2020, Caine appeared in only a single three-minute scene as Sir Michael Crosby, a sharp-tongued British intelligence veteran dining in a wood-paneled London club. At first glance, it played like a delightful wink to longtime fans—cultured, razor-dry, unmistakably Caine.

[MOVIE DIALOGUE INSERT]
Movie Title: Tenet (2020)
Scene Description: Sir Michael Crosby hosts the Protagonist in the London dining club, casually unpacking global intrigue over lunch before closing their exchange.
Character: Sir Michael Crosby & The Protagonist
Dialogue Context: Crisp London lunch wit ("Save the world, then we'll balance the books... Certainly not.") ending with "Goodbye, Sir Michael."
Suggested Duration: 26 seconds
Emotional Purpose: Classic charm subtly shifting into unintended farewell.
Storytelling Purpose: Set up the three quiet words that broke audiences' hearts years later.
Source Or Timecode If Verified: tenet_crosby_lunch_goodbye.mp4 (01:49.00 - 01:72.00 cleanly trimmed)

[CINEMATIC PAUSE]
Visual Direction: Hold silently on Crosby's warm, faint parting smile across the linen tablecloth as music swells softly.
Suggested Duration: 6.5 seconds
Audio Direction: Dear Bruce transitions gently into On the Nature of Daylight (-13 dB).
Emotional Purpose: Let the silence carry the shock of realizing that lunch was his last Nolan scene.

[NARRATOR RESUMES]
Back in 2020, "Goodbye, Sir Michael" sounded like nothing more than a polite parting line between two spies finishing afternoon lunch. Today, knowing Tenet quietly marked Michael Caine's final appearance inside Christopher Nolan's cinema, those three ordinary words ache like an unscripted epitaph. Following Caine's passing at ninety-three, Nolan shared a deeply personal tribute revealing the secret behind their twenty-year partnership: in eight films and thousands of setups together, Caine had never once asked for a second take. Knowing Michael, Nolan wrote, was simply to bask in the glow of good fortune. Even years earlier, as retirement crept closer, Caine had gently urged Nolan to go make a film without him—preparing his friend for the day he could no longer step onto the soundstage.

[ARCHIVE INTERVIEW INSERT]
Interview Subject: Sir Michael Caine (L-Cut Archive Tribute)
Interview Context: Caine's own warm reflection from Film4 & British cinema archives ("And it's been a dream for me. Thank you... My real name is Maurice Micklewhite, it's my father's name") paired via L-Cut across clean Nolan & portrait photography.
Verified Source: caine_inception_qa_2018.mp4 (00:93.50 - 00:97.00) + caine_nolan_tribute_archive.mp4 clean audio span
Suggested Duration: 18 seconds
Information Or Emotion Provided: Genuine gratitude straight from Caine's own voice, honoring both his father and his lifelong love of film.

[CINEMATIC PAUSE]
Visual Direction: Slow, breathless visual weave across Caine's quiet expressions—Alfred in Florence, Brand at Saturn, Miles in Paris, Cutter on stage, Crosby at lunch.
Suggested Duration: 7.5 seconds
Audio Direction: On the Nature of Daylight crests warmly (-12.5 dB).
Emotional Purpose: Unhurried stillness uniting twenty years of memories.

[NARRATOR RESUMES]
He never needed the loudest monologue in the theater to command the room. He only needed one honest glance, and a single sentence delivered like he meant every living syllable.

[TRANSITION]
Strings sustain softly right into the Memorial Ending.
""",

    "part_06_ending": """[NARRATOR]
For more than eight decades—from East London fish markets to the highest peaks of modern cinema—Sir Michael Caine proved that greatness on screen is never measured by volume. Whether lifting a broken hero from the ashes, pleading with humanity not to surrender gently to the dark, or standing quietly at the edge of a dream to tell us we are home, he lent every impossible story a deeply human soul.

[MOVIE DIALOGUE INSERT]
Movie Title: Nolan x Caine Cross-Film Audio Mosaic (L-Cut)
Scene Description: Serene visual tribute across calm widescreen landscapes and timeless portraits while five iconic Caine lines echo delicately in sequence.
Character: Alfred, Professor Brand, Miles, Cutter, Crosby
Dialogue Context: "So that we can learn to pick ourselves up... Never... Rage, rage against the dying of the light... If I'm in it, it's reality... Goodbye, Sir Michael."
Suggested Duration: 20 seconds
Emotional Purpose: Spine-tingling emotional mosaic weaving all five stories back into one voice.
Storytelling Purpose: Close with Caine's own unmistakable cadence echoing over silent images.
Source Or Timecode If Verified: Whisper-verified mosaic clips across Parts 1-5

[CINEMATIC PAUSE]
Visual Direction: Hold cleanly on serene portrait of Sir Michael Caine (1933-2026) gently fading toward deep black; zero subtitles.
Suggested Duration: 9 seconds
Audio Direction: On the Nature of Daylight holds warmly, then decays slowly into complete peace.
Emotional Purpose: Quiet reverence and space for farewell.

[NARRATOR RESUMES]
Thank you for every unforgettable moment, Sir Michael. Rest easy.
""",
}

def main():
    base = Path(r"F:\AME_caine_003")
    parts_root = base / "parts"
    scripts_dir = base / "scripts"
    total_words = 0
    master_a = ["# COMPLETE 7-PART FINAL MASTER SCRIPT — REMEMBERING SIR MICHAEL CAINE (1933–2026)\n"]
    master_b = []

    targets = {
        "part_00_hook": 95,
        "part_01_batman": 385,
        "part_02_interstellar": 350,
        "part_03_inception": 305,
        "part_04_prestige": 235,
        "part_05_tenet": 335,
        "part_06_ending": 85,
    }

    for pid, raw in SCRIPTS.items():
        parsed = parse_memorial_script(raw)
        total_words += parsed.narrator_word_count
        pdir = parts_root / pid
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "script_master.md").write_text(raw.strip() + "\n", encoding="utf-8")
        export_abc_outputs(parsed, pdir, target_words=targets[pid])
        a_txt = (pdir / "A_MASTER_EDITING_SCRIPT.md").read_text(encoding="utf-8")
        b_txt = (pdir / "B_CLEAN_NARRATOR_SCRIPT.txt").read_text(encoding="utf-8")
        master_a.append(f"\n## {pid} ({parsed.narrator_word_count} words / target {targets[pid]})\n\n{a_txt}")
        master_b.append(f"### {pid}\n{b_txt}\n")
        print(f"{pid}: {parsed.narrator_word_count} narrator words (target {targets[pid]})")

    (scripts_dir / "ALL_7_PARTS_MASTER_A.md").write_text("\n".join(master_a), encoding="utf-8")
    (scripts_dir / "ALL_7_PARTS_CLEAN_NARRATOR_B.txt").write_text("\n".join(master_b), encoding="utf-8")
    print(f"TOTAL NARRATOR WORDS: {total_words}")

if __name__ == "__main__":
    main()
