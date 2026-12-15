"""The assistant: requests in plain English, typed or spoken.

"How many people came in after lunch?", "Turn on privacy blur", "Alert me
when someone is holding a cup", "What can you see?" The language model that
answers questions about the picture (see vlm.py) also sorts each request
into one of a few kinds and fills in that kind's details. Ordinary code then
does the work: it reads the event log, changes a dashboard setting, starts
an alert rule, or passes a question about the picture on to the model.

The model never runs anything itself. It can only choose among the kinds
below, its replies are forced into a fixed JSON shape by llama-server, and
all arithmetic on times is done here. Things that cannot be undone (reset
the counts, move the counting line) are not among the kinds on purpose.

Two small requests to the model (first the kind, then that kind's details)
were both faster and more accurate with a 2B model than one request asking
for everything at once.
"""

import json
import re
import time
from collections import deque
from datetime import datetime

try:
    from src.store import count_events
except ImportError:  # run directly as `python src/app.py`
    from store import count_events

MAX_CHARS = 200
MAX_RULE_CHARS = 120
RECENT = 10             # requests remembered for /api/state (in memory only)

KINDS = ("count", "people", "device", "switch", "mode", "alert", "alert_off",
         "look", "other")

KIND_PROMPT = """You sort requests made to a people-counting camera. Reply with JSON giving the kind of request.
Kinds:
- count: how many people came in, went out, or stepped into the restricted zone, today or during part of today. "How many people came in today?", "How many left after 3 pm?", "How many arrivals this morning?"
- people: who is here right now: how many people are inside, in the room, or in view. "How many people are inside?", "Is the room empty?"
- device: the computer board itself: its temperature, power use, speed or memory. "How hot is the board?", "How much power are you using?", "How fast is it running?"
- switch: turn something shown on the video on or off: privacy blur, heatmap, trails, skeleton, show of hands, restricted zone, describing people at the door. "Turn on privacy blur", "Hide the skeletons", "Stop describing people at the door"
- mode: change between counting at the entrance and headcount only. "Switch to headcount mode", "Only count the people in view", "Count people at the entrance again"
- alert: start watching for something that might happen. "Alert me when someone holds a cup", "Tell me if anyone carries a box"
- alert_off: cancel that alert. "Stop watching", "Cancel the alert"
- look: a question that needs a look at the picture: what is visible, what someone is doing or holding, whether an object is there. "What can you see?", "Is there a cup on the table?"
- other: anything else, such as general knowledge, sums or jokes."""

COUNT_PROMPT = """The user asks how many people did something today. Reply with JSON.
"event": in (came in, entered, arrived), out (left, went out, departed), zone (stepped into the restricted zone).
"from" and "to": the start and end of the period as 24-hour HH:MM, each "" when the user gives none.
"last_minutes": for "in the last hour" 60, for "in the last 20 minutes" 20; otherwise 0.
Examples:
"How many people came in today?" -> from "", to "", last_minutes 0
"How many left after 3 pm?" -> from "15:00", to "", last_minutes 0
"How many came in between 9 and 10?" -> from "09:00", to "10:00", last_minutes 0
"How many went out before noon?" -> from "", to "12:00", last_minutes 0
"How many came in during the last half hour?" -> from "", to "", last_minutes 30"""

SWITCH_PROMPT = """The user wants something on the video turned on or off. Reply with JSON.
"feature": privacy (blur or pixelate people), heatmap, trails (paths people walked), skeleton (body joints), hands (show of hands, counting raised hands), zone (restricted zone), narrate (describing or narrating people at the door).
"on": true to turn it on, show it or start it; false to turn it off, hide it, remove it or stop it."""

MODE_PROMPT = """The user wants to change the counting mode. Reply with JSON.
"mode": entrance (count people crossing the line at the door, in and out) or count (headcount only: the people in view)."""

ALERT_PROMPT = """The user wants an alert when something happens in the picture. Reply with JSON.
"rule": what to watch for, as a short statement about the picture. "Alert me when someone is holding a cup" -> "someone is holding a cup". "Tell me if anybody waves" -> "someone is waving"."""


def _obj(**properties):
    return {"type": "object", "properties": properties, "required": list(properties)}


def _enum(*values):
    return {"type": "string", "enum": list(values)}


_TEXT = {"type": "string"}

# what the model may name -> (dashboard setting, how the answer names it, needs a pose model)
FEATURES = {
    "privacy": ("privacy", "Privacy blur is", False),
    "heatmap": ("heatmap", "The heatmap is", False),
    "trails": ("trails", "Trails are", False),
    "skeleton": ("skeleton", "Skeletons are", True),
    "hands": ("hands", "Show of hands is", True),
    "zone": ("zone_on", "The restricted zone is", False),
    "narrate": ("narrate", "Describing people at the door is", False),
}

# kind -> (prompt, shape of the reply, most tokens it can need)
DETAILS = {
    "count": (COUNT_PROMPT, _obj(event=_enum("in", "out", "zone"), last_minutes={"type": "integer"},
                                 **{"from": _TEXT, "to": _TEXT}), 48),
    "switch": (SWITCH_PROMPT, _obj(feature=_enum(*FEATURES), on={"type": "boolean"}), 24),
    "mode": (MODE_PROMPT, _obj(mode=_enum("entrance", "count")), 16),
    "alert": (ALERT_PROMPT, _obj(rule=_TEXT), 48),
}


def _reply(llm, system, text, schema, max_tokens):
    raw = llm(system, text, schema, max_tokens)
    try:
        reply = json.loads(raw)
    except ValueError as e:
        raise RuntimeError("The model's reply could not be read.") from e
    if not isinstance(reply, dict):
        raise RuntimeError("The model's reply could not be read.")
    return reply


def interpret(text, llm):
    """What `text` asks for: {"kind": one of KINDS, plus that kind's details}.
    `llm(system, user, schema, max_tokens)` returns the model's reply text;
    raises RuntimeError with a readable message if the model cannot be asked."""
    kind = _reply(llm, KIND_PROMPT, text, _obj(kind=_enum(*KINDS)), 12).get("kind")
    request = {"kind": kind if kind in KINDS else "other"}
    if request["kind"] in DETAILS:
        prompt, schema, max_tokens = DETAILS[request["kind"]]
        request.update(_reply(llm, prompt, text, schema, max_tokens))
    return request


# --- periods of today --------------------------------------------------
# The model is good at pulling "15:00" out of "after 3 pm" and poor at the
# rest, so the rest is decided here: whether a request mentions a time at all
# (it sometimes invents one), whether a time is the start or the end of the
# period, and what "this morning" or "after lunch" mean.
_CLOCK = re.compile(r"^\s*(\d{1,2})(?:[:.h](\d{2}))?\s*(am|pm)?\s*$", re.I)
_MENTIONS_TIME = re.compile(
    r"\d|noon|midday|morning|afternoon|evening|lunch|hour|minute", re.I)
_RELATIVE = re.compile(r"\b(last|past)\b.*\b(hours?|minutes?)\b", re.I)
_AFTER = re.compile(r"\b(after|since|from)\b", re.I)
_BEFORE = re.compile(r"\b(before|until|till|by)\b", re.I)
_NOON = re.compile(r"\b(noon|midday)\b", re.I)
_OTHER_DAY = re.compile(
    r"\b(yesterday|tomorrow|week|month|year|monday|tuesday|wednesday|thursday|"
    r"friday|saturday|sunday)\b", re.I)


def _minutes(value):
    """ "15:00", "9.30", "3 pm" -> minutes after midnight; None if not a time."""
    m = _CLOCK.match(str(value or ""))
    if not m:
        return None
    hour, minute = int(m[1]), int(m[2] or 0)
    if m[3]:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if m[3].lower() == "pm" else 0)
    if hour > 23 or minute > 59:
        return None
    return hour * 60 + minute


def _hhmm(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _named(text):
    """A period given in words: (start, end, words) with the times in
    minutes after midnight (None = open), or None if there is none."""
    before = bool(_BEFORE.search(text)) and not _AFTER.search(text)
    low = text.lower()
    if "lunch" in low:
        return (None, 720, "before 12:00") if before else (780, None, "since 13:00")
    if _NOON.search(text):
        return (None, 720, "before 12:00") if before else (720, None, "since 12:00")
    if "morning" in low:
        return None, 720, "this morning"
    if "afternoon" in low:
        return 720, None, "this afternoon"
    if "evening" in low:
        return 1080, None, "this evening"
    return None


def period(details, text, now=None):
    """The part of today a count is asked for: (start, end, words), with
    start and end as Unix times and words such as "today", "since 13:00",
    "between 09:00 and 10:00", "this morning" or "in the last hour".
    `details` is the model's reply (from, to, last_minutes)."""
    now = time.time() if now is None else now
    midnight = datetime.fromtimestamp(now).replace(
        hour=0, minute=0, second=0, microsecond=0).timestamp()
    today = (midnight, now, "today")
    if not _MENTIONS_TIME.search(text):
        return today
    if _RELATIVE.search(text):
        try:
            last = int(details.get("last_minutes") or 0)
        except (TypeError, ValueError):
            last = 0
        if not 0 < last <= 24 * 60:
            last = 60                       # "in the last hour" is the usual one
        words = "in the last hour" if last == 60 else f"in the last {last} minutes"
        return now - last * 60, now, words
    if not re.search(r"\d", text):
        named = _named(text)
        if named is None:
            return today
        start, end, words = named
    else:
        start, end = _minutes(details.get("from")), _minutes(details.get("to"))
        if start is not None and end is not None and (
                end <= start or len(re.findall(r"\d+(?:[:.]\d+)?", text)) < 2):
            # an end before the start, or two times when the user gave one
            # ("since 2 pm" -> 14:00 to 23:59): keep the one that was said
            start, end = (None, end) if _BEFORE.search(text) and not _AFTER.search(text) else (start, None)
        if (start is None) != (end is None):        # one time: which side is it?
            value = end if start is None else start
            after, before = bool(_AFTER.search(text)), bool(_BEFORE.search(text))
            if after and not before:
                start, end = value, None
            elif before and not after:
                start, end = None, value
        if start is None and end is None:
            return today
        words = (f"between {_hhmm(start)} and {_hhmm(end)}" if None not in (start, end)
                 else f"since {_hhmm(start)}" if end is None else f"before {_hhmm(end)}")
    return (midnight + (start or 0) * 60,
            now if end is None else midnight + end * 60, words)


# --- wording of the answers --------------------------------------------
def _count_answer(event, n, words):
    if event == "zone":
        if n == 0:
            return f"Nobody stepped into the restricted zone {words}."
        times = "once" if n == 1 else f"{n} times"
        return f"Someone stepped into the restricted zone {times} {words}."
    did = "came in" if event == "in" else "left"
    who = "Nobody" if n == 0 else "1 person" if n == 1 else f"{n} people"
    return f"{who} {did} {words}."


def _people_answer(stats):
    seen = int(stats.get("people") or 0)
    view = ("nobody is in view of the camera" if seen == 0 else
            "1 person is in view of the camera" if seen == 1 else
            f"{seen} people are in view of the camera")
    if stats.get("mode") != "entrance":
        return view[0].upper() + view[1:] + " right now."
    inside = max(0, int(stats.get("occupancy") or 0))
    first = ("Nobody is" if inside == 0 else "1 person is" if inside == 1
             else f"{inside} people are")
    return f"{first} inside right now, and {view}."


def _device_answer(stats, telemetry):
    parts = []
    if telemetry.get("temp_c") is not None:
        parts.append(f"running at {round(telemetry['temp_c'])} degrees")
    if telemetry.get("power_w") is not None:
        parts.append(f"drawing {telemetry['power_w']} watts")
    if stats.get("fps"):
        parts.append(f"analysing {round(stats['fps'])} frames per second")
    if not parts:
        return "I have no readings from the board right now."
    text = "The board is " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) + "."
    if telemetry.get("ram_used_mb") and telemetry.get("ram_total_mb"):
        text += (f" It is using {telemetry['ram_used_mb'] / 1024:.1f} of "
                 f"{telemetry['ram_total_mb'] / 1024:.1f} gigabytes of memory.")
    return text


class Assistant:
    def __init__(self, vlm, runtime, db_path, telemetry=None, pose=False):
        self._vlm = vlm
        self._runtime = runtime
        self._db_path = db_path
        self._telemetry = telemetry
        self._pose = pose
        self._recent = deque(maxlen=RECENT)

    def recent(self):
        """The last few requests, newest first: what was asked (for a spoken
        one, what was heard), how it was understood, and the answer or the
        error. Text only, kept in memory, gone when the counter restarts.
        It is how you see why a request went wrong after the fact."""
        return [dict(record) for record in list(self._recent)]

    def remember(self, record, **outcome):
        """File `record` under the recent requests, with its outcome."""
        record.update(outcome)
        record.setdefault("ts", time.time())
        self._recent.appendleft(record)

    def handle(self, text, stats, record=None):
        """Carry out one request. `stats` is the counter's current numbers.
        Yields dicts for the page, one per step: {"understood": ...} once the
        kind of request is known, {"delta": ...} pieces of a streamed answer,
        and last either {"done": True, "answer": ..., "understood": ...,
        "seconds": ...} or {"error": ...}. `record` is what the caller
        already knows about the request (voice.py passes the recording's
        length and level); it is filled in and kept, see recent()."""
        text = " ".join(str(text or "").split())[:MAX_CHARS]
        if not text:
            yield {"error": "Type or say a request first."}
            return
        record = {} if record is None else record
        record["text"] = text
        started = time.monotonic()
        try:
            request = interpret(text, self._vlm.text)
        except RuntimeError as e:
            self.remember(record, error=str(e))
            yield {"error": str(e)}
            return
        if request["kind"] == "look":
            label = "A question about the picture"
            yield {"understood": label}
            for part in self._vlm.ask_stream(text):
                if part.get("done"):
                    part = dict(part, understood=label,
                                seconds=round(time.monotonic() - started, 1))
                    self._vlm.note(part)
                    self.remember(record, understood=label, answer=part.get("answer"),
                                  seconds=part["seconds"])
                elif "error" in part:
                    self.remember(record, understood=label, error=part["error"])
                yield part
            return
        try:
            label, answer = self._act(request, text, stats)
        except Exception as e:      # a failed lookup must not take the page down
            self.remember(record, error=f"That did not work ({e}).")
            yield {"error": f"That did not work ({e})."}
            return
        result = {"question": text, "answer": answer, "understood": label,
                  "seconds": round(time.monotonic() - started, 1), "ts": time.time()}
        self._vlm.note(result)
        self.remember(record, understood=label, answer=answer, seconds=result["seconds"])
        yield {"understood": label}
        yield dict(result, done=True)

    def _act(self, request, text, stats):
        """Do what was asked. Returns (what was understood, the answer)."""
        kind = request["kind"]
        if kind == "count":
            event = request.get("event") if request.get("event") in ("in", "out", "zone") else "in"
            what = {"in": "came in", "out": "left", "zone": "stepped into the restricted zone"}[event]
            if _OTHER_DAY.search(text):
                return f"Count · {what}", "I can only count today's events."
            now = time.time()
            start, end, words = period(request, text, now)
            if start > now:
                return f"Count · {what} · {words}", "That time has not come yet today."
            n = count_events(self._db_path, "zone_in" if event == "zone" else event, start, end)
            return f"Count · {what} · {words}", _count_answer(event, n, words)
        if kind == "people":
            return "Who is here right now", _people_answer(stats)
        if kind == "device":
            telemetry = self._telemetry.snapshot() if self._telemetry else {}
            return "The board's own readings", _device_answer(stats, telemetry)
        if kind == "switch":
            setting, name, needs_pose = FEATURES.get(request.get("feature"), (None, None, False))
            on = request.get("on")
            if setting is None or not isinstance(on, bool):
                return "Switch something on the video", "I did not catch what to switch."
            label = f"Switch · {name.rsplit(' ', 1)[0].lower()} · {'on' if on else 'off'}"
            if needs_pose and not self._pose:
                return label, "That needs a pose model, and the model loaded is not one."
            self._runtime.update({setting: on})
            return label, f"{name} {'on' if on else 'off'}."
        if kind == "mode":
            mode = request.get("mode")
            if mode not in ("entrance", "count"):
                return "Change the counting mode", "I did not catch which mode."
            self._runtime.update({"mode": mode})
            return (f"Counting mode · {'entrance' if mode == 'entrance' else 'headcount'}",
                    "Now counting people who cross the line at the entrance." if mode == "entrance"
                    else "Headcount only: counting the people in view.")
        if kind == "alert":
            rule = " ".join(str(request.get("rule") or "").split()).strip(" .\"'")[:MAX_RULE_CHARS]
            if rule[:1].isupper() and rule[1:2].islower():      # "Someone is..." reads on from "when"
                rule = rule[0].lower() + rule[1:]
            if len(rule) < 3:
                return "Start an alert", "I did not catch what to watch for."
            self._vlm.set_rule(rule)
            return f"Alert rule · {rule}", f"I will alert you when {rule}."
        if kind == "alert_off":
            watching = self._vlm.state().get("watch")
            self._vlm.set_rule(None)
            return "Stop the alert", "Stopped watching." if watching else "No alert was set."
        return "Not about this camera", "I can only help with this camera and its counts."
