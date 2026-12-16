"""Talking to it (src/voice.py), with a stand-in microphone and stand-in
speech models."""

import math
import struct
import unittest

from src import voice as V


def tone(level, seconds=1.5):
    """A recording whose sound level (see voice.loudness) is `level`."""
    n = int(seconds * V.RATE)
    return struct.pack(f"<{n}h", *(round(level * math.sqrt(2) * math.sin(i * 0.3)) for i in range(n)))


class Vlm:
    wants_frames = False        # the speech models stay unloaded


class Assistant:
    def __init__(self):
        self.kept, self.handled = [], []

    def remember(self, record, **outcome):
        self.kept.append(dict(record, **outcome))

    def handle(self, text, stats, record=None):
        self.handled.append(text)
        yield {"understood": "Who is here right now"}
        yield {"done": True, "answer": "Nobody is inside."}


def press(level, heard="How many people are inside?", **config):
    """One press of the talk button that recorded sound at `level`.
    Returns (what the page was sent, which models ran, the assistant)."""
    files = {"stt_server": "a", "stt_model": "b", "tts_python": "c", "tts_voice": "d"}
    voice = V.Voice(dict(files, **config), Vlm())
    ran = []
    voice.stop_recording = lambda: (tone(level), None)
    voice.transcribe = lambda pcm: ran.append("speech-to-text") or heard
    voice.speak = lambda text: ran.append("voice") and None
    assistant = Assistant()
    return list(voice.converse(assistant, {})), ran, assistant


class Transcript(unittest.TestCase):
    def test_whispers_notes_on_sounds_are_not_words(self):
        for raw in (" [BLANK_AUDIO]\n", " (metal clanging)\n", " *Loud noise*\n", "...", "", None):
            self.assertEqual(V.clean_transcript(raw), "", raw)

    def test_speech_is_kept(self):
        self.assertEqual(V.clean_transcript(" How many people came in today?\n"), "How many people came in today?")
        self.assertEqual(V.clean_transcript(" [music] Is anyone here? (door closes)"), "Is anyone here?")

    def test_a_sentence_written_twice_in_a_row_is_kept_once(self):
        self.assertEqual(V.clean_transcript("Describe the scene. Describe the scene."), "Describe the scene.")
        self.assertEqual(V.clean_transcript("Yes. No. Yes."), "Yes. No. Yes.")


class Loudness(unittest.TestCase):
    def test_level_of_a_recording(self):
        self.assertEqual(V.loudness(b""), 0)
        self.assertEqual(V.loudness(bytes(3200)), 0)
        self.assertAlmostEqual(V.loudness(tone(228)), 228, delta=2)
        self.assertAlmostEqual(V.loudness(tone(5000)), 5000, delta=5)

    def test_an_odd_byte_at_the_end_is_ignored(self):
        self.assertAlmostEqual(V.loudness(tone(1000) + b"\x01"), 1000, delta=2)


class TooQuiet(unittest.TestCase):
    """A quiet recording is not a request: Whisper makes up words for
    near-silence ("Thank you.", "Okay.")."""

    def test_a_quiet_room_is_refused_before_any_model_runs(self):
        for level in (0, 228, 550, 999):
            sent, ran, assistant = press(level)
            self.assertEqual(len(sent), 1, level)
            self.assertIn("too quiet", sent[0]["error"])
            self.assertAlmostEqual(sent[0]["level"], level, delta=2)
            self.assertEqual((ran, assistant.handled), ([], []), level)

    def test_it_is_filed_with_its_level_and_the_reason(self):
        _, _, assistant = press(228)
        kept, = assistant.kept
        self.assertEqual((kept["error"], kept["text"], kept["spoken"], kept["audio_s"]),
                         ("too quiet", "", True, 1.5))
        self.assertAlmostEqual(kept["level"], 228, delta=2)

    def test_clear_speech_is_heard_handled_and_answered_aloud(self):
        sent, ran, assistant = press(5000)
        self.assertEqual(sent[0]["heard"], "How many people are inside?")
        self.assertEqual(assistant.handled, ["How many people are inside?"])
        self.assertEqual(ran, ["speech-to-text", "voice"])
        self.assertTrue(any(part.get("done") for part in sent))

    def test_just_above_the_cut_off_passes(self):
        self.assertEqual(press(1010)[1][:1], ["speech-to-text"])

    def test_loud_but_no_words(self):
        sent, ran, assistant = press(5000, heard="")
        self.assertIn("did not catch", sent[0]["error"])
        self.assertEqual(assistant.handled, [])

    def test_the_cut_off_can_be_set_in_the_config(self):
        self.assertEqual(press(400, min_level=300)[1][:1], ["speech-to-text"])
        sent, ran, _ = press(2000, min_level=3000)
        self.assertIn("too quiet", sent[0]["error"])
        self.assertEqual(ran, [])


if __name__ == "__main__":
    unittest.main()
