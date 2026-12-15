"""Text-to-speech worker: keeps a Piper voice loaded and turns text into audio.

Started by voice.py, under the Python that Piper is installed in (not the
counter's own; see the README), with the voice's .onnx file as its argument.

It reads one JSON object per line on standard input ({"text": "..."}) and
answers each on standard output with a 4-byte big-endian length followed by
that many bytes of WAV audio; length 0 means the text could not be spoken.
One frame of length 0 is sent first, when the voice has loaded.
"""

import io
import json
import os
import sys
import wave


def main():
    # keep the reply channel to ourselves: anything a library prints goes to the log
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        from piper_tts import PiperVoice
    except ImportError:         # Piper before the package was renamed
        from piper import PiperVoice
    voice = PiperVoice.load(sys.argv[1])

    def send(data):
        out.write(len(data).to_bytes(4, "big") + data)
        out.flush()

    send(b"")
    for line in sys.stdin:
        audio = b""
        try:
            text = str(json.loads(line).get("text") or "").strip()
            if text:
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as wav:
                    voice.synthesize_wav(text, wav)
                audio = buffer.getvalue()
        except Exception as e:      # one bad sentence must not end the worker
            print(f"[tts] could not speak {line!r}: {e}", file=sys.stderr, flush=True)
        send(audio)


if __name__ == "__main__":
    main()
