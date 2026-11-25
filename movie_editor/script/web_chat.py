"""Send prompts to a chat website (ChatGPT / Gemini / Claude) in a real, visible browser using the user's login.

EXPERIMENTAL. These sites' terms do not allow automated use; the user accepted the account risk.
Kept deliberately gentle: one prompt at a time, pauses between prompts, visible window, and it never tries
to get past a login, captcha or verification page; it waits for the user to handle it.

The answer is found through text markers the model is asked to write around its JSON, so the code does
not depend on each site's page structure (which changes often). Only the input box needs selectors.
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

BEGIN, END = "BEGIN_AME_PLAN", "END_AME_PLAN"
MARKER_INSTRUCTION = (f"\n\nFORMAT OF YOUR ANSWER: write the line {BEGIN} immediately before the JSON "
                      f"and the line {END} immediately after it.")
REMINDER = f"Please repeat the same JSON answer, with the line {BEGIN} before it and the line {END} after it."


@dataclass(frozen=True)
class Site:
    name: str
    url: str
    inputs: tuple[str, ...]
    sends: tuple[str, ...]


_GENERIC_INPUTS = ("div[contenteditable='true']", "textarea")
_GENERIC_SENDS = ("button[aria-label*='Send' i]", "button[data-testid='send-button']")
SITES = {
    "chatgpt": Site("ChatGPT", "https://chatgpt.com/", ("#prompt-textarea", *_GENERIC_INPUTS),
                    ("button[data-testid='send-button']", "#composer-submit-button", *_GENERIC_SENDS)),
    "claude": Site("Claude", "https://claude.ai/new", ("div.ProseMirror[contenteditable='true']", *_GENERIC_INPUTS),
                   ("button[aria-label='Send message']", *_GENERIC_SENDS)),
    "gemini": Site("Gemini", "https://gemini.google.com/app",
                   ("rich-textarea div[contenteditable='true']", "div.ql-editor[contenteditable='true']", *_GENERIC_INPUTS),
                   ("button.send-button", *_GENERIC_SENDS)),
}


class WebChatError(RuntimeError):
    pass


def _json_object(chunk: str) -> str | None:
    chunk = re.sub(r"^\s*```(?:json)?|```\s*$", "", chunk.strip(), flags=re.MULTILINE)
    start, end = chunk.find("{"), chunk.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        json.loads(chunk[start:end + 1])
    except json.JSONDecodeError:
        return None
    return chunk[start:end + 1]


def extract_marked(text: str) -> str | None:
    """The last complete BEGIN..END block whose content is valid JSON (the prompt's own mention is skipped)."""
    limit = len(text)
    while True:
        b = text.rfind(BEGIN, 0, limit)
        if b < 0:
            return None
        e = text.find(END, b + len(BEGIN))
        if e >= 0:
            found = _json_object(text[b + len(BEGIN):e])
            if found:
                return found
        limit = b


def _find_browser_channel() -> str | None:
    candidates = {"chrome": [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                             r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"],
                  "msedge": [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                             r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]}
    for channel, paths in candidates.items():
        if any(Path(p).exists() for p in paths):
            return channel
    return None


class WebChatClient:
    """Lazy: the browser opens on the first prompt. Use close() (or a with-block) when done."""

    def __init__(self, site: str | Site, profile_dir: Path, log: Callable[[str], None] = print,
                 answer_timeout_s: float = 600, user_wait_s: float = 900, pause_s: tuple[float, float] = (6, 14),
                 poll_s: float = 2.0, headless: bool = False):
        self.site = SITES[site] if isinstance(site, str) else site
        self.profile_dir = Path(profile_dir)
        self.log = log
        self.answer_timeout_s, self.user_wait_s, self.pause_s, self.poll_s = answer_timeout_s, user_wait_s, pause_s, poll_s
        self.headless = headless
        self._pw = self._context = self.page = None
        self._last_sent = 0.0
        self.calls = 0

    # ---------- browser ----------
    def _start(self) -> None:
        if self.page is not None:
            return
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise WebChatError("playwright is not installed (run install.bat again)") from exc
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._pw = sync_playwright().start()
        options = dict(headless=self.headless, no_viewport=True)
        channel = _find_browser_channel()
        if channel:
            options["channel"] = channel
        self._context = self._pw.chromium.launch_persistent_context(str(self.profile_dir), **options)
        self.page = self._context.pages[0] if self._context.pages else self._context.new_page()

    def close(self) -> None:
        for closer in (lambda: self._context and self._context.close(), lambda: self._pw and self._pw.stop()):
            try:
                closer()
            except Exception:
                pass
        self._pw = self._context = self.page = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------- steps ----------
    def _visible(self, selectors: tuple[str, ...]):
        for sel in selectors:
            try:
                loc = self.page.locator(sel)
                for i in range(min(loc.count(), 5)):
                    if loc.nth(i).is_visible():
                        return loc.nth(i)
            except Exception:
                continue
        return None

    def _wait_for_input(self):
        deadline, told = time.monotonic() + self.user_wait_s, False
        quick = time.monotonic() + 20
        while time.monotonic() < deadline:
            box = self._visible(self.site.inputs)
            if box is not None:
                return box
            if not told and time.monotonic() > quick:
                self.log(f"web: {self.site.name} needs you: log in / finish any verification in the browser window "
                         f"(waiting up to {int(self.user_wait_s // 60)} min)")
                told = True
            time.sleep(self.poll_s)
        raise WebChatError(f"{self.site.name}: chat box not found (not logged in, verification, or the page changed)")

    def _box_text_length(self, box) -> int:
        try:
            return len(box.inner_text(timeout=2000).strip())
        except Exception:
            try:
                return len((box.input_value(timeout=2000) or "").strip())
            except Exception:
                return 0

    def _type(self, box, text: str) -> None:
        box.click()
        self.page.keyboard.insert_text(text)
        time.sleep(1.0)
        if self._box_text_length(box) >= min(200, len(text) // 2):
            return
        # Fallback: paste through the clipboard (some editors ignore synthetic text input).
        self._context.grant_permissions(["clipboard-read", "clipboard-write"], origin=self.site.url)
        self.page.evaluate("t => navigator.clipboard.writeText(t)", text)
        box.click()
        self.page.keyboard.press("Control+A")
        self.page.keyboard.press("Control+V")
        time.sleep(2.0)

    def _send(self, box) -> None:
        before = self._box_text_length(box)
        self.page.keyboard.press("Enter")
        time.sleep(2.5)
        if before and self._box_text_length(box) >= before * 0.5:
            button = self._visible(self.site.sends)
            if button is None:
                raise WebChatError(f"{self.site.name}: could not send the prompt (send button not found)")
            button.click()

    def _page_text(self) -> str:
        try:
            return self.page.locator("body").inner_text(timeout=10000)
        except Exception:
            return ""

    def _wait_answer(self, timeout_s: float) -> str | None:
        deadline = time.monotonic() + timeout_s
        last, stable_since = None, time.monotonic()
        while time.monotonic() < deadline:
            time.sleep(self.poll_s)
            text = self._page_text()
            found = extract_marked(text)
            if found:
                time.sleep(self.poll_s)  # let the final characters render, then confirm
                again = extract_marked(self._page_text())
                return again or found
            if text != last:
                last, stable_since = text, time.monotonic()
            elif time.monotonic() - stable_since > 45:
                return None  # the page stopped changing without a marked answer
        return None

    def _pace(self) -> None:
        gap = random.uniform(*self.pause_s) - (time.monotonic() - self._last_sent)
        if self._last_sent and gap > 0:
            time.sleep(gap)

    # ---------- public ----------
    def ask(self, prompt: str) -> str:
        """Open a new chat, send the prompt, return the JSON text of the answer."""
        self._start()
        self._pace()
        self.page.goto(self.site.url, wait_until="domcontentloaded")
        box = self._wait_for_input()
        self._type(box, prompt + MARKER_INSTRUCTION)
        self._send(box)
        self._last_sent = time.monotonic()
        self.calls += 1
        answer = self._wait_answer(self.answer_timeout_s)
        if answer is None:  # one polite reminder in the same chat
            box = self._wait_for_input()
            self._type(box, REMINDER)
            self._send(box)
            answer = self._wait_answer(self.answer_timeout_s / 2)
        if answer is None:
            raise WebChatError(f"{self.site.name}: no usable answer (limit reached, error message, or timeout)")
        return answer
