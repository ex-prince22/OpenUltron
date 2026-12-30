"""Ultron assistant tools: memory, reminders, calendar, morning brief, screen
reading, media/volume/brightness, files, clipboard, lock and power.

Same interface as pc_control: TOOLS, NAMES, run(name, args, said) and
execute(action, args) for actions the user approved.

Safety (OWASP LLM01/LLM06, memory poisoning):
- Tools that store or read something personal (remember, reminders, clipboard,
  screen) only run when the user's own words ask for it (`said`), so text
  injected through a web page, email or calendar invite can't trigger them.
- Screen reading uses the LOCAL vision model only: screenshots never leave the PC.
- Files: only the user's own folders are searched, secret-looking files are
  never listed, only files from the last search can be opened, and opening a
  program/script or moving a file needs a yes.
- Power actions (sleep/restart/shut down) need a yes; lock does not.
"""

from __future__ import annotations

import base64
import ctypes
import io
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import webbrowser
from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import tomllib

from ultron import languages
from ultron.core.paths import get_config_dir
from ultron.core.utils import open_path
from ultron.first_run import ollama_host
from ultron.server.ultron_safety import _lock, db, looks_secret

logger = logging.getLogger(__name__)
# httpx logs every request URL at INFO; Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)

LOCAL_URL = ollama_host()
VISION_MODEL = os.environ.get("ULTRON_VISION_MODEL", "qwen3.5:2b")
# Loading the model takes ~17-50 s; kept loaded it answers in ~5 s. It holds
# ~2.7 GB of the GPU's 4 GB while loaded. ponytail: "-1" (always loaded) by
# default; set ULTRON_VISION_KEEP=30m to free the GPU for games after 30 idle minutes.
VISION_KEEP: Any = os.environ.get("ULTRON_VISION_KEEP", "-1")
VISION_KEEP = (
    int(VISION_KEEP) if VISION_KEEP.lstrip("-").isdigit() else VISION_KEEP
)  # Ollama wants -1 as a number


def _fn(
    name: str,
    desc: str,
    props: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props or {},
                **({"required": required} if required else {}),
            },
        },
    }


_S = {"type": "string"}
_I = {"type": "integer"}

TOOLS = [
    _fn(
        "remember",
        "Save a fact the user explicitly asked you to remember (e.g. 'remember I live in Pune').",
        {"fact": _S},
        ["fact"],
    ),
    _fn(
        "forget",
        "Delete a remembered fact the user asked you to forget.",
        {"fact": _S},
        ["fact"],
    ),
    _fn("recall", "List everything the user asked you to remember."),
    _fn(
        "set_reminder",
        "Set a reminder/alarm. Give 'at' as local 'YYYY-MM-DD HH:MM' OR 'in_minutes'.",
        {"text": _S, "at": _S, "in_minutes": _I},
        ["text"],
    ),
    _fn("list_reminders", "List upcoming reminders."),
    _fn(
        "cancel_reminder",
        "Cancel a reminder by its id or words.",
        {"id_or_text": _S},
        ["id_or_text"],
    ),
    _fn(
        "calendar_events",
        "The user's Google Calendar events for a day ('today', 'tomorrow' or YYYY-MM-DD).",
        {"day": _S, "days": _I},
    ),
    _fn(
        "add_calendar_event",
        "Add an event to the user's Google Calendar (opens it pre-filled; the user clicks Save). "
        "'start' is local 'YYYY-MM-DD HH:MM'.",
        {"title": _S, "start": _S, "minutes": _I},
        ["title", "start"],
    ),
    _fn(
        "morning_brief",
        "Everything for a morning brief: weather, unread mail, today's calendar, reminders and top news.",
        {
            "city": {
                "type": "string",
                "description": "User's home city if known from memory",
            }
        },
    ),
    _fn(
        "read_screen",
        "Look at the user's screen (local vision model, private) and answer a question about it. "
        "Set monitor only when the user names one: 1 = main screen, then 2, 3 for the "
        "others from left to right.",
        {"question": _S, "monitor": _I},
    ),
    _fn(
        "media_control",
        "Control music/video and volume: play_pause, next, previous, stop, mute, volume_up, "
        "volume_down, or set_volume with level 0-100. play_pause also pauses or resumes a "
        "video with sound in the user's browser (YouTube, a Facebook reel); a muted one "
        "needs its Unmute clicked first.",
        {"action": _S, "level": _I},
        ["action"],
    ),
    _fn("set_brightness", "Set screen brightness 0-100.", {"level": _I}, ["level"]),
    _fn(
        "find_files",
        "Find files in the user's Desktop/Documents/Downloads/Pictures/Videos/Music, newest first. "
        "name = words in the file name (may be empty), kind = extension like pdf/jpg/docx, folder = e.g. Downloads.",
        {"name": _S, "kind": _S, "folder": _S},
    ),
    _fn(
        "open_file",
        "Open a file from the last find_files result by its number.",
        {"number": _I},
        ["number"],
    ),
    _fn(
        "move_file",
        "Move a file from the last find_files result into Desktop/Documents/Downloads/Pictures/Videos/Music "
        "(asks the user first).",
        {"number": _I, "to_folder": _S},
        ["number", "to_folder"],
    ),
    _fn(
        "read_clipboard",
        "Read the text the user copied (only when they ask about what they copied).",
    ),
    _fn("lock_pc", "Lock the PC now."),
    _fn(
        "power",
        "Sleep, restart or shut down the PC (asks the user first). Turning it off is "
        "'shut down', never 'sleep'.",
        {"action": {"type": "string", "enum": ["sleep", "restart", "shut down"]}},
        ["action"],
    ),
    _fn(
        "create_business_pdf",
        "Create a formatted PDF report for any business idea or suggestion, covering "
        "overview, pros, cons, success/failure verdict & risks, step-by-step setup guide, "
        "and location-specific notes. Saves to Documents/Ultron Reports.",
        {
            "title": _S,
            "summary": _S,
            "pros": _S,
            "cons": _S,
            "verdict": _S,
            "setup_guide": _S,
            "location_notes": _S,
        },
        ["title", "pros", "cons", "verdict", "setup_guide"],
    ),
    _fn(
        "run_protocol",
        "Activate a JARVIS workspace protocol/mode ('edit' for DaVinci Resolve + Audacity, "
        "'accounting' for TallyPrime + Excel, 'work' for VS Code + Terminal, 'study' for OneNote + Chrome, "
        "'client_call' for Zoom + OneNote, 'trading' for Chrome + Excel, 'focus' to mute/dim, "
        "'lockdown' to minimize all windows, mute audio, and lock PC).",
        {
            "mode": {
                "type": "string",
                "enum": [
                    "edit",
                    "accounting",
                    "work",
                    "study",
                    "client_call",
                    "trading",
                    "focus",
                    "lockdown",
                ],
            }
        },
        ["mode"],
    ),
    _fn(
        "read_document",
        "Read text or table data from a PDF, Excel (.xlsx), CSV, or text document in "
        "Desktop/Documents/Downloads (pass 'number' from last find_files, or 'name' and optional 'folder').",
        {"number": _I, "name": _S, "folder": _S},
    ),
    _fn(
        "play_youtube",
        "Search YouTube for a video, podcast, or song and open the top match directly in the browser to play.",
        {"query": _S},
        ["query"],
    ),
    _fn(
        "skip_ads",
        "Find and click a 'Skip Ad' / 'Skip Ads' / 'Skip' button in the active browser or video window.",
    ),
    _fn(
        "take_screenshot",
        "Capture the full screen as a PNG in Pictures/Screenshots, copy it to clipboard, and open it.",
    ),
    _fn(
        "organize_downloads",
        "Sort loose files in the Downloads folder into PDFs, Images, Videos, Documents, Archives, and Installers (asks first).",
    ),
    _fn(
        "save_note",
        "Save a quick note, summary, or clipboard text to Documents/Ultron Notes as a Markdown file.",
        {"title": _S, "content": _S},
        ["title", "content"],
    ),
    _fn(
        "app_mastery",
        "Get expert shortcuts and workflows for any desktop app (action='lookup', 'learn', or 'list'). "
        "Always call this before operating complex apps like DaVinci Resolve, TallyPrime, Excel, Word, "
        "PowerPoint, VS Code, Audacity, VLC, or Zoom, or to save a new app workflow the user teaches.",
        {"action": _S, "app": _S, "skill": _S},
        ["action"],
    ),
    _fn(
        "suit_diagnostic",
        "Run a full JARVIS hardware and system diagnostic (CPU, RAM, GPU, battery, disk, internet).",
    ),
    _fn(
        "project_tracker",
        "Track ongoing projects and tasks (action='add', 'update', 'list', 'done').",
        {"action": _S, "name": _S, "status": _S},
        ["action"],
    ),
    _fn(
        "write_clipboard",
        "Copy text onto the Windows clipboard (use after polishing or translating clipboard text).",
        {"text": _S},
        ["text"],
    ),
    _fn(
        "deep_work",
        "Start a Pomodoro / deep-work focus session for 'minutes' (mutes audio and sets a voice check-in reminder).",
        {"minutes": _I, "goal": _S},
        ["minutes"],
    ),
    _fn(
        "expense_tracker",
        "Track expenses and monthly subscriptions in INR/Rs (action='add', 'summary', 'subscriptions', 'delete').",
        {
            "action": _S,
            "amount": {"type": "number"},
            "category": _S,
            "note": _S,
            "recurring": {"type": "boolean"},
        },
        ["action"],
    ),
    _fn(
        "code_agent",
        "Claude-Code-style coding power for any project folder: read/search files (auto), "
        "write/edit code files or run terminal/test commands (asks confirmation first).",
        {
            "action": {
                "type": "string",
                "enum": ["read", "search", "write", "run"],
            },
            "path": _S,
            "pattern": _S,
            "content": _S,
            "command": _S,
            "cwd": _S,
        },
        ["action"],
    ),
    _fn(
        "app_macro",
        "Run a one-shot expert keyboard macro in an open app: "
        "tally_sales, tally_purchase, tally_payment, tally_receipt, excel_autosum, excel_filter, "
        "davinci_split, davinci_deliver.",
        {
            "macro": {
                "type": "string",
                "enum": [
                    "tally_sales",
                    "tally_purchase",
                    "tally_payment",
                    "tally_receipt",
                    "excel_autosum",
                    "excel_filter",
                    "davinci_split",
                    "davinci_deliver",
                ],
            }
        },
        ["macro"],
    ),
]
NAMES = {t["function"]["name"] for t in TOOLS}


def _asked(said: str, pattern: str) -> bool:
    return re.search(pattern, said or "", re.I) is not None


def _untrusted(source: str, data: Any) -> dict[str, Any]:
    return {"untrusted": source, "data": data}


# -- memory --------------------------------------------------------------------


def memory_facts(limit: int = 40) -> list[str]:
    with _lock, db() as con:
        return [
            r[0]
            for r in con.execute(
                "SELECT fact FROM memory ORDER BY id DESC LIMIT ?", (limit,)
            )
        ]


# -- reminders + events ----------------------------------------------------------
# Events (fired reminders, the morning brief) wait here until the HUD or the
# desktop app picks them up to speak them; Telegram gets them immediately.
_EVENTS: deque[dict[str, Any]] = deque(maxlen=50)
_HUD_LISTENING = {"at": 0.0}


def push_event(kind: str, text: str) -> None:
    _EVENTS.append({"kind": kind, "text": text, "ts": time.time()})
    remember_said(text)


# Everything Ultron said lately, from any app (desktop, HUD). With two apps on, each
# mic hears the other's voice; the server is the one place that knows all of it.
_SAID: deque[tuple[float, str]] = deque(maxlen=40)


def remember_said(text: str) -> None:
    if text.strip():
        _SAID.append((time.time(), text))


def is_own_echo(heard: str) -> bool:
    """Heard text that is Ultron's own words from the last 20 s coming back. An echo
    repeats them in order, so a heard word counts only inside a run of 3+ words Ultron
    also said in a row (first 4 letters is enough: recognizers mishear a little).
    Echo = 4+ words, 70% in such runs. The user reusing a few of its words is not."""
    h = re.findall(r"[a-z0-9']+", heard.lower())
    p = re.findall(
        r"[a-z0-9']+", " ".join(t for at, t in _SAID if time.time() - at < 20).lower()
    )
    if len(h) < 4:
        return False

    def same(a: str, b: str) -> bool:
        return a == b or (len(a) >= 4 and b.startswith(a[:4]))

    cut = [False] * len(h)
    for i in range(len(h)):
        for j in range(len(p)):
            k = 0
            while i + k < len(h) and j + k < len(p) and same(h[i + k], p[j + k]):
                k += 1
            if k >= 3:
                cut[i : i + k] = [True] * k
    return sum(cut) >= 0.7 * len(h)


def pop_events() -> list[dict[str, Any]]:
    out = []
    while _EVENTS:
        out.append(_EVENTS.popleft())
    return out


def _parse_when(at: str | None, in_minutes: Any) -> datetime | None:
    if in_minutes not in (None, ""):
        try:
            return datetime.now() + timedelta(minutes=float(in_minutes))
        except (TypeError, ValueError):
            return None
    raw = str(at or "").strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%H:%M"):
        try:
            when = datetime.strptime(raw[:19], fmt)
        except ValueError:
            continue
        if fmt == "%H:%M":
            when = datetime.combine(date.today(), when.time())
            if when < datetime.now():
                when += timedelta(days=1)
        return when
    return None


def _nice(dt: datetime) -> str:
    day = (
        "today"
        if dt.date() == date.today()
        else "tomorrow"
        if dt.date() == date.today() + timedelta(1)
        else f"{dt:%a %d %b}"
    )
    return f"{dt:%I:%M %p}".lstrip("0") + f" {day}"


def _telegram(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    try:
        cfg = tomllib.loads(
            (get_config_dir() / "config.toml").read_text(encoding="utf-8")
        )
        chats = str(
            cfg.get("channel", {}).get("telegram", {}).get("allowed_chat_ids", "")
        )
    except Exception:
        chats = ""
    if not token:
        return
    for chat in filter(None, (c.strip() for c in chats.split(","))):
        try:
            httpx.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat, "text": text},
                timeout=15,
            )
        except Exception as exc:  # never log the URL: it contains the token
            logger.warning("Telegram notify failed: %s", type(exc).__name__)


def _kv(key: str, value: str | None = None) -> str | None:
    with _lock, db() as con:
        if value is not None:
            con.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, value))
            return value
        row = con.execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        return row[0] if row else None


_ALERT_AT: dict[str, float] = {}
_SESSION_START = time.time()


def _check_system_alerts() -> None:
    """Proactive JARVIS suit-style alerts for low battery, critical RAM, and 90-min break reminders."""
    import psutil

    now = time.time()
    if now - _SESSION_START >= 5400 and now - _ALERT_AT.get("break", _SESSION_START) >= 5400:
        _ALERT_AT["break"] = now
        push_event(
            "alert",
            "Sir, you have been working continuously for 90 minutes. I recommend taking a 5-minute water and eye break.",
        )
    hr = datetime.now().hour
    if 0 <= hr < 4 and now - _SESSION_START >= 1200 and now - _ALERT_AT.get("late", 0.0) >= 7200:
        _ALERT_AT["late"] = now
        push_event(
            "alert",
            "It's past midnight, Sir. Shall I save a quick note of where you left off so you can wrap up?",
        )
    bat = psutil.sensors_battery()
    if (
        bat is not None
        and not bat.power_plugged
        and bat.percent <= 20
        and now - _ALERT_AT.get("battery", 0.0) > 1800
    ):
        _ALERT_AT["battery"] = now
        push_event(
            "alert",
            f"Sir, battery power is down to {int(bat.percent)} percent. I recommend plugging in the charger.",
        )
    mem = psutil.virtual_memory()
    if mem.percent >= 92 and now - _ALERT_AT.get("ram", 0.0) > 1800:
        _ALERT_AT["ram"] = now
        push_event(
            "alert",
            f"Sir, memory usage has reached {int(mem.percent)} percent. Would you like me to close unused apps?",
        )


def _scheduler() -> None:
    """Fire due reminders and the daily morning brief (checked every 15 s)."""
    brief_at = os.environ.get("ULTRON_BRIEF_TIME", "08:00")
    while True:
        try:
            _check_system_alerts()
            with _lock, db() as con:
                due = con.execute(
                    "SELECT id, text FROM reminders WHERE done=0 AND due<=?",
                    (time.time(),),
                ).fetchall()
                con.executemany(
                    "UPDATE reminders SET done=1 WHERE id=?", [(r[0],) for r in due]
                )
            for _id, text in due:
                push_event("reminder", f"Reminder: {text}")
                _telegram(f"⏰ Reminder: {text}")
            now = datetime.now()
            today = now.strftime("%Y-%m-%d")
            # ponytail: one brief per day, between the set time and noon (PC may boot late).
            if (
                brief_at
                and f"{now:%H:%M}" >= brief_at
                and now.hour >= 6
                and _kv("brief_sent") != today
            ):
                _kv("brief_sent", today)
                from ultron.server import ultron_brain

                text, _ = ultron_brain.reply(
                    "brief",
                    [
                        {
                            "role": "user",
                            "content": f"Give me a natural spoken daily brief for {now:%A %d %B %Y, %I:%M %p}. Do not use any markdown or asterisks.",
                        }
                    ],
                )
                text = ultron_brain.persona(text)
                push_event("brief", text)
                _telegram(f"☀️ {text}")
        except Exception:
            logger.warning("Ultron scheduler error", exc_info=True)
        time.sleep(15)


def _warm_vision() -> None:
    """Load the local model now so the first screen read (and cloud fallback) is fast."""
    try:
        httpx.post(
            f"{LOCAL_URL}/api/generate",
            json={
                "model": VISION_MODEL,
                "keep_alive": VISION_KEEP,
                "options": {
                    "num_ctx": 8192,
                    "num_gpu": int(os.environ.get("ULTRON_NUM_GPU", "999")),
                },
            },
            timeout=180,
        )
    except Exception as exc:
        logger.warning("Couldn't preload %s: %s", VISION_MODEL, exc)


def start() -> None:
    threading.Thread(target=_scheduler, name="ultron-scheduler", daemon=True).start()
    threading.Thread(
        target=_warm_vision, name="ultron-warm-vision", daemon=True
    ).start()


# -- calendar ---------------------------------------------------------------------
_CAL_CACHE: dict[str, Any] = {"at": 0.0, "cal": None}


def _calendar() -> Any:
    import icalendar

    url = os.environ.get("GOOGLE_CALENDAR_ICS", "").strip()
    if not url.startswith("https://"):
        raise RuntimeError(
            "Calendar isn't connected yet: add GOOGLE_CALENDAR_ICS (the secret iCal address) to cloud-keys.env"
        )
    if time.time() - _CAL_CACHE["at"] > 300:
        r = httpx.get(url, timeout=20, follow_redirects=True)
        r.raise_for_status()
        _CAL_CACHE.update(at=time.time(), cal=icalendar.Calendar.from_ical(r.content))
    return _CAL_CACHE["cal"]


def _day(raw: str | None) -> date:
    raw = (raw or "today").strip().lower()
    if raw == "tomorrow":
        return date.today() + timedelta(days=1)
    if raw == "yesterday":
        return date.today() - timedelta(days=1)
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return date.today()


def calendar_events(day: str | None = "today", days: int = 1) -> list[dict[str, str]]:
    import recurring_ical_events

    start = datetime.combine(_day(day), datetime.min.time()).astimezone()
    end = start + timedelta(days=max(1, min(int(days or 1), 7)))
    out = []
    for ev in recurring_ical_events.of(_calendar()).between(start, end):
        s = ev.get("DTSTART").dt
        all_day = not isinstance(s, datetime)
        when = s if all_day else s.astimezone()
        out.append(
            {
                "title": str(ev.get("SUMMARY", "(no title)"))[:120],
                "when": f"{when:%a %d %b}" + ("" if all_day else f" {when:%I:%M %p}"),
                "location": str(ev.get("LOCATION", ""))[:80],
                "_sort": str(when),
            }
        )
    out.sort(key=lambda e: e.pop("_sort"))
    return out


# -- screen ------------------------------------------------------------------------


def _monitors() -> list[tuple[int, int, int, int]]:
    """Each monitor's box on the desktop: the main one first, then left to right."""
    from ctypes import wintypes

    boxes: list[tuple[int, int, int, int]] = []

    @ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )
    def add(_monitor, _dc, rect, _data):
        r = rect.contents
        boxes.append((r.left, r.top, r.right, r.bottom))
        return True

    user32 = ctypes.windll.user32
    aware = user32.SetThreadDpiAwarenessContext
    aware.argtypes, aware.restype = [ctypes.c_void_p], ctypes.c_void_p
    # real pixels, as ImageGrab uses; a scaled screen would give a wrong box otherwise
    before = aware(ctypes.c_void_p(-4))
    try:
        user32.EnumDisplayMonitors(None, None, add, 0)
    finally:
        aware(before)
    # Windows puts the main monitor's corner at 0, 0
    return sorted(boxes, key=lambda b: (b[:2] != (0, 0), b))


def read_screen(question: str, monitor: int = 0) -> str:
    from PIL import ImageGrab

    if monitor:
        boxes = _monitors()
        if not 1 <= monitor <= len(boxes):
            return f"There is no monitor {monitor}; {len(boxes)} connected."
        img = ImageGrab.grab(bbox=boxes[monitor - 1], all_screens=True)
    else:
        img = ImageGrab.grab()
    # ponytail: 896 px reads ~5 s warm on a GTX 1650 (1280 px: ~9 s); first use adds model load time.
    img.thumbnail((896, 896))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=70)
    r = httpx.post(
        f"{LOCAL_URL}/api/chat",
        timeout=180,
        json={
            "model": VISION_MODEL,
            "stream": False,
            "think": False,
            "keep_alive": VISION_KEEP,
            "options": {
                "num_ctx": 8192,
                "num_gpu": int(os.environ.get("ULTRON_NUM_GPU", "999")),
            },
            "messages": [
                {
                    "role": "user",
                    "content": (question or "Describe what is on this screen.")
                    + " Answer briefly in plain English.",
                    "images": [base64.b64encode(buf.getvalue()).decode()],
                }
            ],
        },
    )
    r.raise_for_status()
    return (r.json().get("message", {}).get("content") or "").strip()


# -- media / input -------------------------------------------------------------------
_VK = {
    "play_pause": 0xB3,
    "next": 0xB0,
    "previous": 0xB1,
    "stop": 0xB2,
    "mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
}


def _tap(vk: int, times: int = 1) -> None:
    for _ in range(times):
        ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk, 0, 2, 0)


# -- files ---------------------------------------------------------------------------
_HOME = Path.home()
_FOLDERS = ["Desktop", "Documents", "Downloads", "Pictures", "Videos", "Music"]
_SKIP_DIRS = {
    "node_modules",
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "AppData",
    "$RECYCLE.BIN",
}
_SECRET_FILE = re.compile(
    r"(\.env$|\.pem$|\.key$|\.pfx$|\.p12$|\.kdbx$|id_rsa|id_ed25519|password|passwd|secret|"
    r"credential|wallet|seed|recovery|cloud-keys|token)",
    re.I,
)
_RISKY_EXT = {
    ".exe",
    ".msi",
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".vbe",
    ".js",
    ".jse",
    ".wsf",
    ".hta",
    ".scr",
    ".lnk",
    ".jar",
    ".py",
    ".pyw",
    ".reg",
    ".com",
    ".cpl",
    ".msc",
    ".url",
    ".iso",
    ".img",
    # macOS `open` runs .command/.terminal files and launches .app bundles.
    ".app",
    ".command",
    ".terminal",
}
_LAST_FILES: list[Path] = []


def _roots(folder: str | None) -> list[Path]:
    names = [
        f for f in _FOLDERS if folder and f.lower() == folder.strip().lower()
    ] or _FOLDERS
    roots = [_HOME / n for n in names]
    roots += [p / n for p in _HOME.glob("OneDrive*") for n in names]
    return [r for r in roots if r.is_dir()]


def find_files(name: str = "", kind: str = "", folder: str = "") -> list[Path]:
    words = [w for w in re.split(r"\W+", (name or "").lower()) if w]
    ext = "." + kind.strip(". ").lower() if kind and kind.strip(". ") else ""
    hits: list[tuple[float, Path]] = []
    scanned = 0
    for root in _roots(folder):
        base_depth = len(root.parts)
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [
                d
                for d in dirs
                if d not in _SKIP_DIRS
                and not d.startswith(".")
                and len(Path(dirpath).parts) - base_depth < 4
            ]
            for f in files:
                scanned += 1
                low = f.lower()
                if (
                    _SECRET_FILE.search(low)
                    or (ext and not low.endswith(ext))
                    or not all(w in low for w in words)
                ):
                    continue
                p = Path(dirpath) / f
                try:
                    hits.append((p.stat().st_mtime, p))
                except OSError:
                    pass
            if scanned > 60000:  # ponytail: scan cap keeps it ~1-2 s on a big disk
                break
    hits.sort(reverse=True)
    return [p for _, p in hits[:10]]


def _show(p: Path) -> str:
    try:
        return str(p.relative_to(_HOME))  # no username/full path to the cloud
    except ValueError:
        return p.name


def _clipboard() -> str:
    r = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Clipboard -Raw",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=10,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return (r.stdout or "").strip()


# -- dispatcher ------------------------------------------------------------------------


def _esc_html(text: str) -> str:
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _lines_html(text: str) -> str:
    items = [
        re.sub(r"^\s*[-*•\d.)]+\s*", "", line).strip()
        for line in str(text or "").splitlines()
        if line.strip()
    ]
    if not items:
        return "<p>—</p>"
    return "<ul>" + "".join(f"<li>{_esc_html(item)}</li>" for item in items) + "</ul>"


def _render_business_pdf(args: dict[str, Any]) -> Path:
    import tempfile

    title = str(args.get("title") or "Business Idea Report").strip()
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", title).strip("_")[:48] or "business_report"
    out_dir = _HOME / "Documents" / "Ultron Reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_path = out_dir / f"{slug}_{stamp}.pdf"

    creator = os.environ.get("ULTRON_CREATOR", "Prince Maddheshiya").strip()
    city = os.environ.get("ULTRON_HOME_CITY", "").strip()
    pin = os.environ.get("ULTRON_PIN_CODE", "").strip()
    loc_badge = " · ".join(p for p in (city, f"PIN {pin}" if pin else "") if p)

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_esc_html(title)}</title>
<style>
  @page {{ size: A4; margin: 16mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1a1d24; line-height: 1.5; margin: 0; }}
  .header {{ background: #14171f; color: #fff; padding: 20px 24px; border-radius: 10px; border-left: 6px solid #ff2a1f; margin-bottom: 18px; }}
  .header h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .meta {{ font-size: 12px; color: #cbd5e1; }}
  .card {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 18px; margin-bottom: 14px; page-break-inside: avoid; }}
  .card h2 {{ margin: 0 0 8px; font-size: 15px; color: #0f172a; text-transform: uppercase; letter-spacing: .5px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .pros {{ border-left: 4px solid #16a34a; background: #f0fdf4; }}
  .cons {{ border-left: 4px solid #dc2626; background: #fef2f2; }}
  .verdict {{ border-left: 4px solid #2563eb; background: #eff6ff; }}
  ul {{ margin: 6px 0 0 18px; padding: 0; }}
  li {{ margin-bottom: 5px; font-size: 13.5px; }}
  p {{ margin: 0; font-size: 13.5px; white-space: pre-wrap; }}
</style>
</head>
<body>
  <div class="header">
    <h1>{_esc_html(title)}</h1>
    <div class="meta">Prepared by Ultron for {_esc_html(creator)} · {datetime.now():%d %b %Y, %I:%M %p}{(' · ' + _esc_html(loc_badge)) if loc_badge else ''}</div>
  </div>
  {f'<div class="card"><h2>Overview</h2><p>{_esc_html(args["summary"])}</p></div>' if args.get("summary") else ''}
  <div class="grid">
    <div class="card pros"><h2>Pros (Advantages)</h2>{_lines_html(args.get("pros", ""))}</div>
    <div class="card cons"><h2>Cons (Risks &amp; Challenges)</h2>{_lines_html(args.get("cons", ""))}</div>
  </div>
  <div class="card verdict"><h2>Success vs Failure Verdict</h2><p>{_esc_html(args.get("verdict", ""))}</p></div>
  <div class="card"><h2>Step-by-Step Setup Guide</h2>{_lines_html(args.get("setup_guide", ""))}</div>
  {f'<div class="card"><h2>Location &amp; Market Notes</h2><p>{_esc_html(args["location_notes"])}</p></div>' if args.get("location_notes") else ''}
</body>
</html>"""

    edge_paths = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    edge = next((p for p in edge_paths if p.exists()), None)
    if edge is None:
        html_path = pdf_path.with_suffix(".html")
        html_path.write_text(html, encoding="utf-8")
        return html_path

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html)
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            [
                str(edge),
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                tmp_path.as_uri(),
            ],
            capture_output=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    return pdf_path


def run(name: str, args: dict[str, Any], said: str) -> Any:
    if name == "remember":
        fact = re.sub(r"\s+", " ", str(args.get("fact", ""))).strip()[:300]
        if not _asked(
            said,
            rf"\b({languages.phrases('remember')})\b",
        ):
            return "Only save memories when the user explicitly asks you to remember something."
        if not fact:
            return "Nothing to remember."
        if looks_secret(fact):
            return "I don't store passwords, codes or keys. Keep those in a password manager."
        with _lock, db() as con:
            con.execute(
                "INSERT OR IGNORE INTO memory (fact, ts) VALUES (?,?)",
                (fact, time.time()),
            )
            con.execute(
                "DELETE FROM memory WHERE id <= (SELECT MAX(id) - 200 FROM memory)"
            )
        return f"Remembered: {fact}"

    if name == "forget":
        words = str(args.get("fact", "")).strip()
        if not words or not _asked(said, rf"\b({languages.phrases('forget')})\b"):
            return "Only forget things when the user asks."
        with _lock, db() as con:
            n = con.execute(
                "DELETE FROM memory WHERE fact LIKE ?", (f"%{words}%",)
            ).rowcount
        return f"Forgot {n} thing(s)." if n else "I had nothing like that saved."

    if name == "recall":
        return {"remembered": memory_facts(200)}

    if name == "set_reminder":
        text = str(args.get("text", "")).strip()[:200]
        if not _asked(said, rf"\b({languages.phrases('remind')})\b"):
            return "Only set reminders the user asked for."
        when = _parse_when(args.get("at"), args.get("in_minutes"))
        if not text or when is None:
            return "I need what to remind about and when (local 'YYYY-MM-DD HH:MM' or in_minutes)."
        if when < datetime.now() - timedelta(minutes=1):
            return f"{when:%Y-%m-%d %H:%M} is in the past. Ask the user for the right time."
        with _lock, db() as con:
            con.execute(
                "INSERT INTO reminders (due, text) VALUES (?,?)",
                (when.timestamp(), text),
            )
        return f"Reminder set for {_nice(when)}: {text}"

    if name == "list_reminders":
        with _lock, db() as con:
            rows = con.execute(
                "SELECT id, due, text FROM reminders WHERE done=0 ORDER BY due"
            ).fetchall()
        return {
            "reminders": [
                {"id": i, "when": _nice(datetime.fromtimestamp(d)), "text": t}
                for i, d, t in rows
            ]
        }

    if name == "cancel_reminder":
        key = str(args.get("id_or_text", "")).strip()
        with _lock, db() as con:
            if key.isdigit():
                n = con.execute(
                    "UPDATE reminders SET done=1 WHERE done=0 AND id=?", (int(key),)
                ).rowcount
            else:
                n = con.execute(
                    "UPDATE reminders SET done=1 WHERE done=0 AND text LIKE ?",
                    (f"%{key}%",),
                ).rowcount
        return f"Cancelled {n} reminder(s)." if n else "No matching reminder."

    if name == "calendar_events":
        return _untrusted(
            "the user's calendar (event titles may come from other people)",
            calendar_events(args.get("day"), args.get("days") or 1),
        )

    if name == "add_calendar_event":
        title = str(args.get("title", "")).strip()[:150]
        start = _parse_when(args.get("start"), None)
        if not title or start is None:
            return "I need a title and a start time (local 'YYYY-MM-DD HH:MM')."
        end = start + timedelta(minutes=int(args.get("minutes") or 60))
        fmt = "%Y%m%dT%H%M%S"
        url = (
            "https://calendar.google.com/calendar/render?action=TEMPLATE"
            f"&text={quote(title)}&dates={start:{fmt}}/{end:{fmt}}"
        )
        webbrowser.open(url)
        return f"I've opened '{title}' for {_nice(start)} in Google Calendar. Ask the user to click Save there."

    if name == "morning_brief":
        from ultron.server import ultron_brain

        brief: dict[str, Any] = {"date": f"{datetime.now():%A %d %B}"}
        city = str(args.get("city") or os.environ.get("ULTRON_HOME_CITY", "")).strip()
        parts = {
            "weather": (lambda: ultron_brain.get_weather(city)) if city else None,
            "email": lambda: ultron_brain.check_email(3),
            "calendar": lambda: calendar_events("today"),
            "news": lambda: [
                {"title": n.get("title"), "source": n.get("source")}
                for n in __import__("ddgs")
                .DDGS()
                .news("India top news today", max_results=4)
            ],
        }
        for key, fn in parts.items():
            try:
                brief[key] = (
                    fn()
                    if fn
                    else "unknown city: ask the user to say 'remember I live in <city>'"
                )
            except Exception as exc:
                brief[key] = f"unavailable ({exc})"
        brief["reminders_today"] = [
            r
            for r in run("list_reminders", {}, "")["reminders"]
            if r["when"].endswith("today")
        ]
        return _untrusted("weather, inbox, calendar and news", brief)

    if name == "read_screen":
        if not _asked(
            said,
            r"\b(screen|display|monitor|window|looking at|on my (pc|laptop|computer)|dekh|see this|what('s| is) this)\b",
        ):
            return "Only look at the screen when the user asks about their screen."
        # The local model's answer goes straight to the user; the cloud model never sees it.
        return {
            "final": read_screen(
                str(args.get("question", "")), int(args.get("monitor") or 0)
            )
            or "I couldn't make out the screen."
        }

    if name == "media_control":
        action = str(args.get("action", "")).lower().replace(" ", "_").replace("-", "_")
        if action == "set_volume":
            level = max(0, min(int(args.get("level") or 0), 100))
            _tap(_VK["volume_down"], 50)  # to 0, then up in 2% steps
            _tap(_VK["volume_up"], round(level / 2))
            return f"Volume set to about {level}%."
        if action in ("volume_up", "volume_down"):
            _tap(_VK[action], 5)
            return f"Volume {'up' if action.endswith('up') else 'down'} 10%."
        if action in _VK:
            _tap(_VK[action])
            return f"Done: {action.replace('_', ' ')}."
        return f"Unknown media action {action}."

    if name == "set_brightness":
        level = max(0, min(int(args.get("level") or 0), 100))
        r = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods | "
                f"Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{{Timeout=1;Brightness={level}}}) | Out-Null",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return (
            f"Brightness set to {level}%."
            if r.returncode == 0
            else "This screen doesn't allow brightness control."
        )

    if name == "find_files":
        found = find_files(
            str(args.get("name", "")),
            str(args.get("kind", "")),
            str(args.get("folder", "")),
        )
        _LAST_FILES[:] = found
        if not found:
            return "No matching files in the user's folders."
        return _untrusted(
            "file names on the PC",
            [
                {
                    "number": i + 1,
                    "file": _show(p),
                    "modified": f"{datetime.fromtimestamp(p.stat().st_mtime):%d %b %Y %H:%M}",
                    "size_kb": round(p.stat().st_size / 1024),
                }
                for i, p in enumerate(found)
            ],
        )

    if name in ("open_file", "move_file"):
        try:
            p = _LAST_FILES[int(args.get("number")) - 1]
        except (TypeError, ValueError, IndexError):
            return "Use a number from the last find_files result (search first)."
        if name == "move_file":
            dest = next(
                (
                    f
                    for f in _FOLDERS
                    if f.lower() == str(args.get("to_folder", "")).strip().lower()
                ),
                None,
            )
            if dest is None:
                return f"I can only move files into {', '.join(_FOLDERS)}."
            return {
                "confirm": f"I'm about to move {p.name} to {dest}. Say yes to move it, or cancel.",
                "action": "move_file",
                "args": {"path": str(p), "to": dest},
            }
        if p.suffix.lower() in _RISKY_EXT or (
            os.name != "nt"
            and os.access(p, os.X_OK)  # `open` runs any executable-bit file
        ):
            return {
                "confirm": f"{p.name} is a program or script; opening it runs it. Say yes to run it, or cancel.",
                "action": "open_file",
                "args": {"path": str(p)},
            }
        open_path(str(p))  # a non-executable file the user searched for
        return f"Opened {p.name}."

    if name == "read_clipboard":
        if not _asked(said, r"\b(clipboard|copied|copy|paste)\b"):
            return "Only read the clipboard when the user asks about what they copied."
        text = _clipboard()[:4000]
        return _untrusted("the clipboard", text or "(the clipboard has no text)")

    if name == "lock_pc":
        ctypes.windll.user32.LockWorkStation()
        return "PC locked."

    if name == "power":
        action = str(args.get("action", "")).lower().strip()
        action = {
            "shutdown": "shut down",
            "shut_down": "shut down",
            "reboot": "restart",
        }.get(action, action)
        if action not in ("sleep", "restart", "shut down"):
            return "I can sleep, restart or shut down the PC."
        return {
            "confirm": f"I'm about to {action} the PC. Unsaved work may be lost. Say yes to {action}, or cancel.",
            "action": "power",
            "args": {"action": action},
        }

    if name == "create_business_pdf":
        out_path = _render_business_pdf(args)
        open_path(str(out_path))
        return f"Saved business report PDF to {out_path} and opened it."

    if name == "run_protocol":
        from ultron.server import pc_control

        mode = str(args.get("mode", "")).strip().lower()
        protocols = {
            "edit": ["davinci resolve", "audacity 4.0"],
            "accounting": ["tallyprime", "excel", "google chrome"],
            "work": ["visual studio code", "windows powershell"],
            "study": ["onenote", "google chrome"],
            "client_call": ["zoom workplace", "onenote"],
            "trading": ["google chrome", "excel"],
        }
        if mode == "client_call":
            media_control("set_volume", 80)
        if mode == "focus":
            set_brightness(60)
            media_control("mute")
            return "Focus Protocol activated, Sir. Brightness set to 60% and audio muted."
        if mode == "lockdown":
            subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(New-Object -ComObject Shell.Application).MinimizeAll()",
                ],
                capture_output=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            media_control("mute")
            ctypes.windll.user32.LockWorkStation()
            return "Lockdown Protocol activated, Sir. All windows minimized, audio muted, and PC locked."
        apps = protocols.get(mode)
        if not apps:
            return "Available protocols are edit, accounting, work, focus, and lockdown."
        opened = [pc_control.run("open_app", {"name": a}, said) for a in apps]
        return f"{mode.title()} Protocol activated, Sir: " + "; ".join(opened)

    if name == "read_document":
        p: Path | None = None
        if args.get("number"):
            n = int(args["number"])
            if 1 <= n <= len(_LAST_FILES):
                p = _LAST_FILES[n - 1]
        if p is None:
            hits = find_files(
                name=str(args.get("name", "") or ""),
                folder=str(args.get("folder", "") or ""),
            )
            _LAST_FILES[:] = hits
            p = hits[0] if hits else None
        if p is None or not p.exists():
            return "I couldn't find that document in your folders, Sir."
        if _SECRET_FILE.search(p.name.lower()) or looks_secret(p.name):
            return "I don't read secret or credential files."
        ext = p.suffix.lower()
        try:
            if ext == ".pdf":
                from pypdf import PdfReader

                reader = PdfReader(str(p))
                text = "\n".join(
                    (page.extract_text() or "") for page in reader.pages[:12]
                ).strip()
            elif ext in (".xlsx", ".xlsm"):
                import openpyxl

                wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
                lines: list[str] = []
                for sheet in wb.sheetnames[:3]:
                    ws = wb[sheet]
                    lines.append(f"[Sheet: {sheet}]")
                    for idx, row in enumerate(ws.iter_rows(values_only=True)):
                        if idx >= 50:
                            break
                        vals = [str(c) if c is not None else "" for c in row[:12]]
                        if any(vals):
                            lines.append(" | ".join(vals))
                wb.close()
                text = "\n".join(lines).strip()
            elif ext in (".csv", ".tsv", ".txt", ".md", ".json", ".log"):
                text = p.read_text(encoding="utf-8", errors="replace")[:8000]
            else:
                return f"Unsupported document format {ext} for reading; I can open it with open_file instead."
        except Exception as exc:
            return f"Couldn't read {p.name}: {exc}"
        return {
            "file": p.name,
            "content": (text or "(no extractable text found)")[:6000],
        }

    if name == "play_youtube":
        q = str(args.get("query", "")).strip()[:200]
        if not q:
            return "What would you like me to play on YouTube, Sir?"
        url = f"https://www.youtube.com/results?search_query={quote(q)}"
        try:
            r = httpx.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
                follow_redirects=True,
            )
            m = re.search(r'"videoId":"([a-zA-Z0-9_-]{11})"', r.text)
            if m:
                watch = f"https://www.youtube.com/watch?v={m.group(1)}"
                webbrowser.open(watch)
                return f"Playing top YouTube result for {q}, Sir."
        except Exception:
            pass
        webbrowser.open(url)
        return f"Opened YouTube search for {q}, Sir."

    if name == "skip_ads":
        from ultron.server import desktop_control

        for app_try in ("", "Edge", "Chrome"):
            for label in ("Skip Ad", "Skip Ads", "Skip", "Skip intro"):
                res = desktop_control.run(
                    "desktop_click", {"name": label, "app": app_try}, said
                )
                if isinstance(res, str) and not res.startswith(
                    ("I couldn't", "I can't", "No window")
                ):
                    return "Skipped the ad, Sir."
        return "I couldn't find a Skip Ad button on screen right now, Sir."

    if name == "app_macro":
        from ultron.server import desktop_control

        macro = str(args.get("macro", "")).strip().lower()
        macros = {
            "tally_sales": ("TallyPrime", ["v", "f8"]),
            "tally_purchase": ("TallyPrime", ["v", "f9"]),
            "tally_payment": ("TallyPrime", ["v", "f5"]),
            "tally_receipt": ("TallyPrime", ["v", "f6"]),
            "excel_autosum": ("Excel", ["alt+="]),
            "excel_filter": ("Excel", ["ctrl+shift+l"]),
            "davinci_split": ("DaVinci Resolve", ["ctrl+b"]),
            "davinci_deliver": ("DaVinci Resolve", ["shift+8"]),
        }
        spec = macros.get(macro)
        if not spec:
            return "Unknown macro."
        app_name, keys = spec
        for k in keys:
            desktop_control.run("desktop_keys", {"keys": k, "app": app_name}, said)
        return f"Executed {macro} in {app_name}, Sir."

    if name == "take_screenshot":
        from PIL import ImageGrab

        shot_dir = _HOME / "Pictures" / "Screenshots"
        shot_dir.mkdir(parents=True, exist_ok=True)
        out = shot_dir / f"Jarvis_Screenshot_{datetime.now():%Y%m%d_%H%M%S}.png"
        img = ImageGrab.grab(all_screens=True)
        img.save(str(out))
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.Clipboard]::SetImage([System.Drawing.Image]::FromFile('{out}'))",
            ],
            capture_output=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return f"Screenshot saved to {out} and copied to your clipboard, Sir."

    if name == "organize_downloads":
        dl = _HOME / "Downloads"
        files = [p for p in dl.iterdir() if p.is_file() and not p.name.startswith(".")]
        if not files:
            return "Your Downloads folder is already clean, Sir."
        return {
            "confirm": f"I found {len(files)} files in Downloads to sort into PDFs, Images, Videos, Documents, Archives, and Installers. Say yes to organize them, or cancel.",
            "action": "organize_downloads",
            "args": {"count": len(files)},
        }

    if name == "save_note":
        title = str(args.get("title") or "Quick Note").strip()[:80]
        content = str(args.get("content") or "").strip()
        if not content:
            return "What should I write in the note, Sir?"
        notes_dir = _HOME / "Documents" / "Ultron Notes"
        notes_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", title).strip("_")[:48] or "note"
        note_path = notes_dir / f"{slug}_{datetime.now():%Y%m%d_%H%M%S}.md"
        note_path.write_text(
            f"# {title}\n_{datetime.now():%d %b %Y, %I:%M %p}_\n\n{content}\n",
            encoding="utf-8",
        )
        return f"Saved note to {note_path}, Sir."

    if name == "app_mastery":
        act = str(args.get("action", "lookup")).strip().lower()
        app_q = str(args.get("app", "")).strip()
        skill_txt = str(args.get("skill", "")).strip()[:400]
        playbooks = {
            "davinci resolve": "Pages: Shift+2 Cut, Shift+4 Edit, Shift+5 Fusion, Shift+6 Color, Shift+7 Fairlight, Shift+8 Deliver. Timeline: Space play/pause, J/K/L shuttle, B blade, A select, Ctrl+B split at playhead, Shift+Delete ripple delete, I/O mark in/out, Ctrl+Z undo, Ctrl+S save, Ctrl+M render.",
            "tallyprime": "Gateway: V Vouchers, A Alter, C Create, D Display Reports, B Balance Sheet, P Profit & Loss. Vouchers: F4 Contra, F5 Payment, F6 Receipt, F7 Journal, F8 Sales, F9 Purchase. Actions: F2 Date, Alt+F2 Period, Alt+G Go To, Alt+K Company, Ctrl+A Accept/Save, Ctrl+P Print, Ctrl+E Export, Esc Back.",
            "excel": "Navigation: Ctrl+G Go To cell, Ctrl+Arrow jump edge, Tab/Enter move. Formulas: start with '=' e.g. =SUM(A1:A10), Alt+= AutoSum. Data/Format: Ctrl+Shift+L Filter, Ctrl+T Table, Ctrl+1 Format Cells, Alt+W+F+F Freeze Panes, Ctrl+S Save.",
            "word": "Format: Ctrl+B/I/U Bold/Italic/Underline, Ctrl+Alt+1/2/3 Headings, Ctrl+E Center, Ctrl+L Left. Edit: Ctrl+H Find/Replace, Ctrl+Enter Page Break, Ctrl+A Select All, Ctrl+S Save, Ctrl+P Print.",
            "powerpoint": "Slides: Ctrl+M New Slide, Ctrl+D Duplicate, F5 Start Slideshow, Shift+F5 From Current Slide, Ctrl+S Save.",
            "libreoffice": "Calc/Writer/Impress: Ctrl+S Save, Ctrl+H Find/Replace, Ctrl+P Print, F5 Navigator/Slideshow, Ctrl+Shift+L Filter (Calc).",
            "visual studio code": "Ctrl+Shift+P Command Palette, Ctrl+P Quick Open file, Ctrl+` Toggle Terminal, Ctrl+Shift+F Search in project, Shift+Alt+F Format file, Ctrl+S Save, F5 Run/Debug.",
            "audacity": "Space Play/Stop, Ctrl+I Split clip, Delete Remove selection, Ctrl+1/2/3 Zoom In/Normal/Out, Ctrl+Shift+E Export audio, Ctrl+Z Undo.",
            "vlc media player": "Space Play/Pause, F Fullscreen, M Mute, Ctrl+Up/Down Volume, Alt+Left/Right Jump 10s, ]/[ Speed up/down, S Snapshot.",
            "zoom workplace": "Alt+A Mute/Unmute mic, Alt+V Start/Stop video, Alt+S Share screen, Alt+H Chat, Alt+U Participants, Alt+Q Leave.",
            "chrome": "Ctrl+L Address bar, Ctrl+T New tab, Ctrl+W Close tab, Ctrl+Tab Next tab, Ctrl+Shift+T Reopen closed tab, Ctrl+H History, Ctrl+J Downloads, F12 DevTools.",
            "microsoft edge": "Ctrl+L Address bar, Ctrl+T New tab, Ctrl+W Close tab, Ctrl+Tab Next tab, Ctrl+Shift+T Reopen closed tab, Ctrl+H History, Ctrl+J Downloads, F12 DevTools.",
            "file explorer": "Alt+D Address bar, Ctrl+Shift+N New folder, F2 Rename, Alt+Enter Properties, Ctrl+F Search, Backspace Up folder.",
        }
        with _lock, db() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS app_skills (app TEXT, skill TEXT, ts REAL, PRIMARY KEY(app, skill))"
            )
            if act == "learn":
                if not app_q or not skill_txt:
                    return "Tell me the app name and the workflow or shortcut to learn, Sir."
                con.execute(
                    "INSERT OR IGNORE INTO app_skills (app, skill, ts) VALUES (?,?,?)",
                    (app_q.lower(), skill_txt, time.time()),
                )
                return f"Learned new {app_q} skill: {skill_txt}"
            if act == "list":
                custom = [
                    r[0]
                    for r in con.execute(
                        "SELECT DISTINCT app FROM app_skills ORDER BY app"
                    )
                ]
                return {
                    "built_in_mastery": sorted(playbooks.keys()),
                    "custom_learned_apps": custom,
                }
            # lookup
            low = app_q.lower()
            matched = [
                f"{k}: {v}"
                for k, v in playbooks.items()
                if low in k or k in low
            ]
            rows = con.execute(
                "SELECT skill FROM app_skills WHERE app LIKE ? ORDER BY ts DESC LIMIT 10",
                (f"%{low}%",),
            ).fetchall()
            custom_skills = [r[0] for r in rows]
            if not matched and not custom_skills:
                return (
                    f"No saved playbook for '{app_q}' yet, Sir. Open {app_q} and use "
                    "desktop_elements to inspect its live menus, or teach me with app_mastery action='learn'."
                )
            return {
                "app": app_q,
                "mastery_playbook": matched,
                "custom_learned": custom_skills,
            }

    if name == "suit_diagnostic":
        import shutil
        import psutil

        cpu = psutil.cpu_percent(interval=0.2)
        mem = psutil.virtual_memory()
        disk = shutil.disk_usage(str(_HOME))
        bat = psutil.sensors_battery()
        gpu_info = "unavailable"
        try:
            import pynvml

            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            g_name = pynvml.nvmlDeviceGetName(h)
            if isinstance(g_name, bytes):
                g_name = g_name.decode()
            mi = pynvml.nvmlDeviceGetMemoryInfo(h)
            temp = pynvml.nvmlDeviceGetTemperature(h, 0)
            gpu_info = f"{g_name} ({mi.used / 1e9:.1f}/{mi.total / 1e9:.1f} GB VRAM, {temp}C)"
        except Exception:
            pass
        online = False
        try:
            httpx.head("https://1.1.1.1", timeout=2)
            online = True
        except Exception:
            pass
        return {
            "cpu_percent": round(cpu, 1),
            "ram": f"{mem.used / 1e9:.1f}/{mem.total / 1e9:.1f} GB ({mem.percent}%)",
            "disk_free_gb": round(disk.free / 1e9, 1),
            "battery": (
                f"{int(bat.percent)}% ({'charging' if bat.power_plugged else 'on battery'})"
                if bat
                else "AC power"
            ),
            "gpu": gpu_info,
            "internet": "online" if online else "offline",
        }

    if name == "project_tracker":
        act = str(args.get("action", "list")).strip().lower()
        pname = str(args.get("name", "")).strip()[:100]
        pstatus = str(args.get("status", "in progress")).strip()[:200]
        with _lock, db() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS projects (name TEXT PRIMARY KEY, status TEXT, updated REAL)"
            )
            if act == "add":
                if not pname:
                    return "What is the project name, Sir?"
                con.execute(
                    "INSERT OR REPLACE INTO projects (name, status, updated) VALUES (?,?,?)",
                    (pname, pstatus or "in progress", time.time()),
                )
                return f"Project '{pname}' logged ({pstatus}), Sir."
            if act == "update":
                if not pname:
                    return "Which project should I update, Sir?"
                n = con.execute(
                    "UPDATE projects SET status=?, updated=? WHERE name LIKE ?",
                    (pstatus, time.time(), f"%{pname}%"),
                ).rowcount
                return (
                    f"Updated '{pname}' to: {pstatus}."
                    if n
                    else f"No project named '{pname}' found, Sir."
                )
            if act == "done":
                n = con.execute(
                    "UPDATE projects SET status='completed', updated=? WHERE name LIKE ?",
                    (time.time(), f"%{pname}%"),
                ).rowcount
                return (
                    f"Marked '{pname}' as completed, Sir."
                    if n
                    else f"No project named '{pname}' found, Sir."
                )
            rows = con.execute(
                "SELECT name, status, updated FROM projects ORDER BY updated DESC LIMIT 20"
            ).fetchall()
        return {
            "projects": [
                {
                    "name": n,
                    "status": s,
                    "updated": f"{datetime.fromtimestamp(u):%d %b %H:%M}",
                }
                for n, s, u in rows
            ]
        }

    if name == "write_clipboard":
        text = str(args.get("text", ""))
        if not text:
            return "Nothing to copy to clipboard, Sir."
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value $input"],
            input=text,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=True,
        )
        return "Copied polished text to your clipboard, Sir."

    if name == "deep_work":
        mins = max(1, min(int(args.get("minutes") or 45), 180))
        goal = str(args.get("goal") or "deep work session").strip()[:120]
        due = datetime.now() + timedelta(minutes=mins)
        with _lock, db() as con:
            con.execute(
                "INSERT INTO reminders (due, text) VALUES (?,?)",
                (
                    due.timestamp(),
                    f"Deep work complete ({mins} min on {goal}). Shall we log progress or take a 5-minute break, Sir?",
                ),
            )
        media_control("mute")
        return f"Deep work session started for {mins} minutes on '{goal}', Sir. Audio muted; I'll check in at {due:%I:%M %p}."

    if name == "expense_tracker":
        act = str(args.get("action", "summary")).strip().lower()
        amt = float(args.get("amount") or 0)
        cat = str(args.get("category") or "general").strip()[:60]
        note = str(args.get("note") or "").strip()[:120]
        rec = 1 if args.get("recurring") else 0
        with _lock, db() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS expenses (id INTEGER PRIMARY KEY AUTOINCREMENT, amount REAL, category TEXT, note TEXT, recurring INTEGER, ts REAL)"
            )
            if act == "add":
                if amt <= 0:
                    return "Please tell me the amount in rupees, Sir."
                con.execute(
                    "INSERT INTO expenses (amount, category, note, recurring, ts) VALUES (?,?,?,?,?)",
                    (amt, cat, note, rec, time.time()),
                )
                kind = "recurring subscription" if rec else "expense"
                return f"Logged {kind}: ₹{amt:,.0f} under {cat}{f' ({note})' if note else ''}, Sir."
            if act == "subscriptions":
                rows = con.execute(
                    "SELECT id, amount, category, note FROM expenses WHERE recurring=1 ORDER BY id DESC"
                ).fetchall()
                total = sum(r[1] for r in rows)
                return {
                    "monthly_subscriptions_inr": round(total, 2),
                    "items": [
                        {"id": i, "amount_inr": a, "category": c, "note": n}
                        for i, a, c, n in rows
                    ],
                }
            if act == "delete":
                if note:
                    n = con.execute(
                        "DELETE FROM expenses WHERE note LIKE ? OR category LIKE ?",
                        (f"%{note}%", f"%{note}%"),
                    ).rowcount
                else:
                    n = con.execute(
                        "DELETE FROM expenses WHERE id=(SELECT MAX(id) FROM expenses)"
                    ).rowcount
                return f"Removed {n} expense entry(s), Sir."
            month_start = datetime.now().replace(
                day=1, hour=0, minute=0, second=0, microsecond=0
            ).timestamp()
            rows = con.execute(
                "SELECT amount, category, note, recurring, ts FROM expenses WHERE ts>=? ORDER BY ts DESC",
                (month_start,),
            ).fetchall()
        total = sum(r[0] for r in rows)
        by_cat: dict[str, float] = {}
        for a, c, _n, _r, _t in rows:
            by_cat[c] = round(by_cat.get(c, 0.0) + a, 2)
        return {
            "this_month_total_inr": round(total, 2),
            "by_category": by_cat,
            "recent": [
                {
                    "amount_inr": a,
                    "category": c,
                    "note": n,
                    "recurring": bool(r),
                    "when": f"{datetime.fromtimestamp(t):%d %b}",
                }
                for a, c, n, r, t in rows[:8]
            ],
        }

    if name == "code_agent":
        act = str(args.get("action", "")).strip().lower()
        raw_path = str(args.get("path", "")).strip()
        if act == "read":
            p = Path(raw_path).expanduser()
            if not p.is_file():
                return f"File not found: {raw_path}"
            if _SECRET_FILE.search(p.name.lower()) or looks_secret(p.name):
                return "I don't read secret or credential files."
            return {
                "file": str(p),
                "content": p.read_text(encoding="utf-8", errors="replace")[:8000],
            }
        if act == "search":
            root = Path(raw_path or str(_HOME)).expanduser()
            pat = str(args.get("pattern", "")).strip()
            if not pat or not root.exists():
                return "Need a valid folder path and search pattern, Sir."
            hits: list[str] = []
            for dp, dirs, files in os.walk(root):
                dirs[:] = [
                    d for d in dirs if d not in _SKIP_DIRS and d not in ("node_modules", ".venv", ".git")
                ]
                for f in files:
                    fp = Path(dp) / f
                    if _SECRET_FILE.search(f.lower()) or fp.suffix.lower() in (".png", ".jpg", ".exe", ".dll", ".zip"):
                        continue
                    try:
                        for idx, line in enumerate(
                            fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1
                        ):
                            if pat.lower() in line.lower():
                                hits.append(f"{fp}:{idx}: {line.strip()[:120]}")
                                if len(hits) >= 25:
                                    return {"matches": hits}
                    except OSError:
                        pass
            return {"matches": hits}
        if act == "write":
            p = Path(raw_path).expanduser()
            content = str(args.get("content", ""))
            if not raw_path or _SECRET_FILE.search(p.name.lower()):
                return "Invalid or protected target path."
            return {
                "confirm": f"I'm ready to write {len(content)} characters to {p.name}. Say yes to save it, or cancel.",
                "action": "code_write",
                "args": {"path": str(p), "content": content},
            }
        if act == "run":
            cmd = str(args.get("command", "")).strip()
            cwd = str(args.get("cwd") or str(_HOME)).strip()
            if not cmd:
                return "No command given, Sir."
            return {
                "confirm": f"I'm about to run `{cmd}` in {cwd}. Say yes to run it, or cancel.",
                "action": "code_run",
                "args": {"command": cmd, "cwd": cwd},
            }
        return "Use action='read', 'search', 'write', or 'run'."

    return f"Unknown assistant tool {name}"


def execute(action: str, args: dict[str, Any]) -> str:
    """Run an action the user approved."""
    if action == "open_file":
        open_path(args["path"])  # approved by the user
        return f"Opened {Path(args['path']).name}."
    if action == "move_file":
        src = Path(args["path"])
        dest = _HOME / args["to"] / src.name
        if dest.exists():
            return f"{dest.name} already exists in {args['to']}; I didn't overwrite it."
        shutil.move(str(src), str(dest))
        return f"Moved {src.name} to {args['to']}."
    if action == "organize_downloads":
        dl = _HOME / "Downloads"
        buckets = {
            "PDFs": {".pdf"},
            "Images": {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"},
            "Videos": {".mp4", ".mkv", ".mov", ".avi", ".webm"},
            "Documents": {".docx", ".doc", ".xlsx", ".xls", ".pptx", ".csv", ".txt", ".md"},
            "Archives": {".zip", ".rar", ".7z", ".tar", ".gz"},
            "Installers": {".exe", ".msi", ".msix"},
        }
        moved = 0
        for p in list(dl.iterdir()):
            if not p.is_file() or p.name.startswith(".") or _SECRET_FILE.search(p.name.lower()):
                continue
            ext = p.suffix.lower()
            folder = next((k for k, exts in buckets.items() if ext in exts), None)
            if not folder:
                continue
            dest_dir = dl / folder
            dest_dir.mkdir(exist_ok=True)
            target = dest_dir / p.name
            if not target.exists():
                shutil.move(str(p), str(target))
                moved += 1
        return f"Organized {moved} files in Downloads, Sir."
    if action == "power":
        cmd = {
            "sleep": ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"],
            "restart": ["shutdown", "/r", "/t", "5"],
            "shut down": ["shutdown", "/s", "/t", "5"],
        }[args["action"]]
        subprocess.Popen(cmd, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return (
            f"Okay, {args['action']} in 5 seconds."
            if args["action"] != "sleep"
            else "Going to sleep."
        )
    if action == "code_write":
        p = Path(args["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(args["content"], encoding="utf-8")
        return f"Wrote {p.name}, Sir."
    if action == "code_run":
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", args["command"]],
            cwd=args["cwd"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = (r.stdout or r.stderr or "").strip()[:1500]
        return f"Exit {r.returncode}: {out or '(no output)'}"
    return f"Unknown action {action}"


if __name__ == "__main__":  # self-check of the gates (no side effects)
    assert run("remember", {"fact": "I like tea"}, "what's the weather").startswith(
        "Only"
    )
    assert "don't store" in run(
        "remember", {"fact": "my password: hunter2"}, "remember my password: hunter2"
    )
    assert run(
        "set_reminder", {"text": "x", "in_minutes": 5}, "open google"
    ).startswith("Only")
    assert run("read_clipboard", {}, "open notepad").startswith("Only")
    assert run("read_screen", {}, "send it").startswith("Only")
    assert _parse_when("2030-01-02 18:30", None) == datetime(2030, 1, 2, 18, 30)
    assert run("power", {"action": "shutdown"}, "shut down")["action"] == "power"
    assert (
        _SECRET_FILE.search("cloud-keys.env")
        and _SECRET_FILE.search("id_rsa")
        and not _SECRET_FILE.search("report.pdf")
    )
    t = time.time()
    print(
        "files:",
        [_show(p) for p in find_files(kind="pdf", folder="Downloads")][:3],
        f"{time.time() - t:.1f}s",
    )
    print("assistant tool gates ok")
