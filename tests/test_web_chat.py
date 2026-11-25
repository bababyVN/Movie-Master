import json

import pytest

from movie_editor.script.web_chat import BEGIN, END, MARKER_INSTRUCTION, Site, WebChatClient, _find_browser_channel, extract_marked


def test_extract_marked_skips_prompt_mention_and_unfinished_answer():
    prompt = "Answer as JSON {\"beats\": []}" + MARKER_INSTRUCTION
    assert extract_marked(prompt) is None
    done = prompt + f"\nSure!\n{BEGIN}\n```json\n{{\"beats\": [1]}}\n```\n{END}\n"
    assert json.loads(extract_marked(done)) == {"beats": [1]}
    streaming = done + f"\n{BEGIN}\n{{\"beats\": [2"
    assert json.loads(extract_marked(streaming)) == {"beats": [1]}
    assert extract_marked(prompt + f"\n{BEGIN}\n{{broken json}}\n{END}") is None


class StubWeb:
    def __init__(self, fail_after=None):
        self.prompts, self.fail_after = [], fail_after

    def ask(self, prompt):
        if self.fail_after is not None and len(self.prompts) >= self.fail_after:
            raise RuntimeError("limit reached")
        self.prompts.append(prompt)
        first = int(prompt.split("NARRATION CUES:\n[")[1].split("]")[0])
        return json.dumps({"chapter_persons": [], "beats": [{"cues": [first, 100000], "persons": [], "films": [],
                                                              "queries": ["a stage"], "shot": "any"}]})


def _plan_inputs(chapters=3):
    from movie_editor.chapters import detect_chapters
    from movie_editor.synthetic import lorem_script, text_to_cues
    cues = text_to_cues(lorem_script(3.0, chapters=chapters, seed=1), seed=1)
    return cues, detect_chapters(cues)


def test_web_mode_saves_answers_and_reuses_them(tmp_path):
    from movie_editor.script.visual_plan import build_visual_plan
    cues, chapters = _plan_inputs()
    web = StubWeb()
    result = build_visual_plan(cues, chapters, [], "web", tmp_path, web_client=web, progress=lambda m: None)
    assert not result.pending_prompts and result.beats and len(web.prompts) == len(list(tmp_path.glob("answer_*.json")))
    again = StubWeb()
    build_visual_plan(cues, chapters, [], "web", tmp_path, web_client=again, progress=lambda m: None)
    assert again.prompts == []  # answered prompts are never sent twice


def test_web_failure_falls_back_to_manual_for_the_rest(tmp_path):
    from movie_editor.script.visual_plan import build_visual_plan
    cues, chapters = _plan_inputs()
    web = StubWeb(fail_after=1)
    result = build_visual_plan(cues, chapters, [], "web", tmp_path, web_client=web, progress=lambda m: None)
    assert len(web.prompts) == 1
    assert len(result.pending_prompts) == len(list(tmp_path.glob("prompt_*.txt"))) - 1
    assert any("limit reached" in w for w in result.warnings)


FAKE_CHAT = """<!doctype html><html><body>
<div id="log"></div>
<div id="box" contenteditable="true" style="border:1px solid #888;min-height:40px"></div>
<script>
const box = document.getElementById('box'), log = document.getElementById('log');
box.addEventListener('keydown', e => {
  if (e.key !== 'Enter') return;
  e.preventDefault();
  const text = box.innerText; box.innerText = '';
  const u = document.createElement('div'); u.innerText = text; log.appendChild(u);
  const answer = 'Here is the plan.\\n' + 'BEGIN_AME_PLAN\\n{"beats": [], "chars": ' + text.length + '}\\nEND_AME_PLAN';
  const a = document.createElement('div'); log.appendChild(a);
  let i = 0;
  const timer = setInterval(() => { i += 7; a.innerText = answer.slice(0, i); if (i >= answer.length) clearInterval(timer); }, 50);
});
</script></body></html>"""


@pytest.mark.skipif(_find_browser_channel() is None, reason="no Chrome/Edge installed")
def test_fake_chat_site_round_trip(tmp_path):
    pytest.importorskip("playwright")
    page = tmp_path / "chat.html"
    page.write_text(FAKE_CHAT, encoding="utf-8")
    site = Site("Fake", page.as_uri(), ("#box",), ("#send",))
    prompt = "Plan the beats.\n" * 300  # long, multi-line prompt like the real ones
    with WebChatClient(site, tmp_path / "profile", log=lambda m: None, headless=True, poll_s=0.3,
                       pause_s=(0, 0)) as client:
        answer = json.loads(client.ask(prompt))
        assert answer["beats"] == [] and answer["chars"] > len(prompt) * 0.9
        assert json.loads(client.ask("second prompt"))["chars"] < 400  # a new chat each time
        assert client.calls == 2
