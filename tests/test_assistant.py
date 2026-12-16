"""Requests in plain English (src/assistant.py), with a stand-in for the
language model: each check says what the model replied, and looks at what
the code then did with it."""

import json
import os
import tempfile
import time
import unittest
from datetime import datetime

from src import assistant as A
from src.store import EventStore

NOW = datetime(2026, 6, 15, 15, 30).timestamp()         # a Monday, half past three
MIDNIGHT = datetime(2026, 6, 15).timestamp()
HOUR = 3600


class Model:
    """Replies to the two questions the assistant asks: which kind of
    request this is, and that kind's details."""

    def __init__(self, kind, **details):
        self.kind, self.details = kind, details
        self.fail = self.raw = self.rule = None
        self.noted = []

    def text(self, system, user, schema, max_tokens):
        if self.fail:
            raise RuntimeError(self.fail)
        if self.raw is not None:
            return self.raw
        return json.dumps({"kind": self.kind} if system == A.KIND_PROMPT else self.details)

    def ask_stream(self, question):
        yield {"delta": "A desk "}
        yield {"delta": "and a chair."}
        yield {"done": True, "question": question, "answer": "A desk and a chair."}

    def note(self, result):
        self.noted.append(result)

    def set_rule(self, rule):
        self.rule = rule

    def state(self):
        return {"watch": {"rule": self.rule} if self.rule else None}


class Settings:
    def __init__(self):
        self.changes = {}

    def update(self, changes):
        self.changes.update(changes)


class Board:
    def snapshot(self):
        return {"temp_c": 51.2, "power_w": 7.3, "ram_used_mb": 3072, "ram_total_mb": 7421}


class Clock(unittest.TestCase):
    def test_times_of_day(self):
        for text, minutes in (("15:00", 900), ("3 pm", 900), ("9.30", 570), ("12 am", 0),
                              ("12 pm", 720), ("7", 420), ("25:00", None), ("13 pm", None),
                              ("noon", None), ("", None), (None, None)):
            self.assertEqual(A._minutes(text), minutes, text)


class Period(unittest.TestCase):
    """Which part of today a count is asked for. The model supplies
    "from", "to" and "last_minutes"; the code decides the rest."""

    def period(self, text, **details):
        return A.period(details, text, NOW)

    def test_no_time_mentioned_means_today(self):
        self.assertEqual(self.period("How many people came in today?"), (MIDNIGHT, NOW, "today"))

    def test_a_time_the_model_made_up_is_ignored(self):
        got = self.period("How many people came in today?", **{"from": "09:00", "to": "17:00"})
        self.assertEqual(got, (MIDNIGHT, NOW, "today"))

    def test_after_a_time(self):
        got = self.period("How many left after 3 pm?", **{"from": "15:00", "to": ""})
        self.assertEqual(got, (MIDNIGHT + 15 * HOUR, NOW, "since 15:00"))

    def test_before_a_time(self):
        got = self.period("How many went out before 12?", **{"from": "", "to": "12:00"})
        self.assertEqual(got, (MIDNIGHT, MIDNIGHT + 12 * HOUR, "before 12:00"))

    def test_between_two_times(self):
        got = self.period("How many came in between 9 and 10?", **{"from": "09:00", "to": "10:00"})
        self.assertEqual(got, (MIDNIGHT + 9 * HOUR, MIDNIGHT + 10 * HOUR, "between 09:00 and 10:00"))

    def test_one_time_said_but_the_model_gave_two(self):
        got = self.period("How many came in since 2 pm?", **{"from": "14:00", "to": "23:59"})
        self.assertEqual(got, (MIDNIGHT + 14 * HOUR, NOW, "since 14:00"))

    def test_the_words_decide_which_end_a_single_time_is(self):
        got = self.period("How many left after 3 pm?", **{"from": "", "to": "15:00"})
        self.assertEqual(got, (MIDNIGHT + 15 * HOUR, NOW, "since 15:00"))

    def test_periods_given_in_words(self):
        for text, start, end, words in (
                ("How many came in this morning?", MIDNIGHT, MIDNIGHT + 12 * HOUR, "this morning"),
                ("How many came in this afternoon?", MIDNIGHT + 12 * HOUR, NOW, "this afternoon"),
                ("How many left after lunch?", MIDNIGHT + 13 * HOUR, NOW, "since 13:00"),
                ("How many came in before noon?", MIDNIGHT, MIDNIGHT + 12 * HOUR, "before 12:00"),
                ("How many came in since midday?", MIDNIGHT + 12 * HOUR, NOW, "since 12:00")):
            self.assertEqual(self.period(text), (start, end, words), text)

    def test_the_last_hour_and_the_last_minutes(self):
        self.assertEqual(self.period("How many left in the last hour?", last_minutes=60),
                         (NOW - HOUR, NOW, "in the last hour"))
        self.assertEqual(self.period("How many came in during the last 20 minutes?", last_minutes=20),
                         (NOW - 20 * 60, NOW, "in the last 20 minutes"))
        self.assertEqual(self.period("How many in the past hour?", last_minutes=0),
                         (NOW - HOUR, NOW, "in the last hour"))


class Requests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = os.path.join(folder.name, "counter.db")
        self.store = EventStore(self.db)
        self.addCleanup(self.store.close)
        self.settings = Settings()

    def ask(self, text, model, stats=None, pose=False, record=None):
        """Returns (everything sent to the page, the assistant)."""
        assistant = A.Assistant(model, self.settings, self.db, Board(), pose=pose)
        return list(assistant.handle(text, stats or {}, record)), assistant

    def answer(self, text, model, **more):
        sent, _ = self.ask(text, model, **more)
        self.assertTrue(sent[-1].get("done"), sent)
        return sent[-1]["understood"], sent[-1]["answer"]

    def test_a_count_comes_from_the_event_log(self):
        now = time.time()
        for ts, direction in ((now, "in"), (now, "in"), (now, "out"), (now - 2 * HOUR, "in")):
            self.store.add(1, direction, 0, ts=ts)
        last_hour = Model("count", event="in", last_minutes=60, **{"from": "", "to": ""})
        self.assertEqual(self.answer("How many people came in during the last hour?", last_hour),
                         ("Count · came in · in the last hour", "2 people came in in the last hour."))
        left = Model("count", event="out", last_minutes=0, **{"from": "", "to": ""})
        self.assertEqual(self.answer("How many people left today?", left)[1], "1 person left today.")
        zone = Model("count", event="zone", last_minutes=0, **{"from": "", "to": ""})
        self.assertEqual(self.answer("How many stepped into the zone today?", zone)[1],
                         "Nobody stepped into the restricted zone today.")

    def test_a_reset_starts_the_count_again(self):
        self.store.add(1, "in", 1, ts=time.time() - 1)
        self.store.reset()
        today = Model("count", event="in", last_minutes=0, **{"from": "", "to": ""})
        self.assertEqual(self.answer("How many people came in today?", today)[1], "Nobody came in today.")

    def test_other_days_are_refused(self):
        model = Model("count", event="in", last_minutes=0, **{"from": "", "to": ""})
        self.assertEqual(self.answer("How many people came in yesterday?", model)[1],
                         "I can only count today's events.")

    def test_who_is_here(self):
        stats = {"people": 2, "occupancy": 3, "mode": "entrance"}
        self.assertEqual(self.answer("How many are inside?", Model("people"), stats=stats)[1],
                         "3 people are inside right now, and 2 people are in view of the camera.")
        self.assertEqual(self.answer("Anyone here?", Model("people"), stats={"people": 0, "mode": "count"})[1],
                         "Nobody is in view of the camera right now.")

    def test_the_boards_readings(self):
        self.assertEqual(self.answer("How hot is the board?", Model("device"), stats={"fps": 30.2}),
                         ("The board's own readings",
                          "The board is running at 51 degrees, drawing 7.3 watts and analysing 30 frames "
                          "per second. It is using 3.0 of 7.2 gigabytes of memory."))

    def test_switching_something_on_the_video(self):
        self.assertEqual(self.answer("Turn on privacy blur", Model("switch", feature="privacy", on=True)),
                         ("Switch · privacy blur · on", "Privacy blur is on."))
        self.assertEqual(self.settings.changes, {"privacy": True})
        self.answer("Hide the zone", Model("switch", feature="zone", on=False))
        self.assertEqual(self.settings.changes, {"privacy": True, "zone_on": False})

    def test_show_of_hands_needs_a_pose_model(self):
        hands = Model("switch", feature="hands", on=True)
        self.assertEqual(self.answer("Start a show of hands", hands)[1],
                         "That needs a pose model, and the model loaded is not one.")
        self.assertEqual(self.settings.changes, {})
        self.assertEqual(self.answer("Start a show of hands", hands, pose=True)[1], "Show of hands is on.")
        self.assertEqual(self.settings.changes, {"hands": True})

    def test_a_switch_the_model_did_not_fill_in_changes_nothing(self):
        self.assertEqual(self.answer("Turn it on", Model("switch", feature="lights", on=True))[1],
                         "I did not catch what to switch.")
        self.assertEqual(self.answer("Blur", Model("switch", feature="privacy", on="yes"))[1],
                         "I did not catch what to switch.")
        self.assertEqual(self.settings.changes, {})

    def test_counting_mode(self):
        self.assertEqual(self.answer("Switch to headcount mode", Model("mode", mode="count")),
                         ("Counting mode · headcount", "Headcount only: counting the people in view."))
        self.assertEqual(self.settings.changes, {"mode": "count"})

    def test_an_alert_rule_is_set_and_cancelled(self):
        model = Model("alert", rule='Someone is holding a cup."')
        self.assertEqual(self.answer("Alert me when someone is holding a cup", model),
                         ("Alert rule · someone is holding a cup",
                          "I will alert you when someone is holding a cup."))
        self.assertEqual(model.rule, "someone is holding a cup")
        model.kind = "alert_off"
        self.assertEqual(self.answer("Stop watching", model)[1], "Stopped watching.")
        self.assertIsNone(model.rule)
        self.assertEqual(self.answer("Stop watching", model)[1], "No alert was set.")

    def test_anything_else_is_declined(self):
        declined = "I can only help with this camera and its counts."
        self.assertEqual(self.answer("What is the capital of France?", Model("other"))[1], declined)
        self.assertEqual(self.answer("Reset the counts", Model("reset"))[1], declined)   # not a kind

    def test_a_question_about_the_picture_is_streamed(self):
        model = Model("look")
        sent, assistant = self.ask("What can you see?", model)
        self.assertEqual(sent[:3], [{"understood": "A question about the picture"},
                                    {"delta": "A desk "}, {"delta": "and a chair."}])
        self.assertEqual((sent[3]["answer"], sent[3]["understood"], sent[3]["done"]),
                         ("A desk and a chair.", "A question about the picture", True))
        self.assertEqual(assistant.recent()[0]["answer"], "A desk and a chair.")
        self.assertEqual(len(model.noted), 1)

    def test_nothing_asked(self):
        sent, assistant = self.ask("   ", Model("other"))
        self.assertEqual(sent, [{"error": "Type or say a request first."}])
        self.assertEqual(assistant.recent(), [])

    def test_the_model_cannot_be_asked(self):
        model = Model("count")
        model.fail = "The language model is switched off."
        sent, assistant = self.ask("How many came in?", model)
        self.assertEqual(sent, [{"error": "The language model is switched off."}])
        self.assertEqual(assistant.recent()[0]["error"], "The language model is switched off.")

    def test_a_reply_that_is_not_json(self):
        model = Model("count")
        model.raw = "Sure! Here you go"
        sent, _ = self.ask("How many came in?", model)
        self.assertEqual(sent, [{"error": "The model's reply could not be read."}])

    def test_a_long_request_is_cut(self):
        sent, assistant = self.ask("why " * 200, Model("other"))
        self.assertEqual(len(assistant.recent()[0]["text"]), A.MAX_CHARS)

    def test_the_last_ten_requests_are_kept_newest_first(self):
        assistant = A.Assistant(Model("other"), self.settings, self.db)
        for n in range(12):
            list(assistant.handle(f"request {n}", {}))
        recent = assistant.recent()
        self.assertEqual([r["text"] for r in recent], [f"request {n}" for n in range(11, 1, -1)])
        self.assertEqual(set(recent[0]), {"text", "understood", "answer", "seconds", "ts"})
        recent[0]["text"] = "changed"                       # a copy: the log itself is not touched
        self.assertEqual(assistant.recent()[0]["text"], "request 11")

    def test_a_spoken_request_keeps_what_voice_knew_about_it(self):
        heard = {"spoken": True, "audio_s": 2.4, "level": 5200}
        _, assistant = self.ask("How many are inside?", Model("people"), record=heard)
        kept = assistant.recent()[0]
        self.assertEqual((kept["spoken"], kept["audio_s"], kept["level"], kept["text"]),
                         (True, 2.4, 5200, "How many are inside?"))


if __name__ == "__main__":
    unittest.main()
