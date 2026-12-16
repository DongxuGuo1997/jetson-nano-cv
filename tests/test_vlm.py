"""The language model's settings (src/vlm.py). Nothing is loaded here."""
import unittest

from src.vlm import VLM

FILES = {"server": "llama-server", "model": "model.gguf", "mmproj": "mmproj.gguf"}


class Autostart(unittest.TestCase):
    def test_the_model_starts_with_the_counter_unless_told_not_to(self):
        self.assertTrue(VLM(dict(FILES)).autostart)
        self.assertTrue(VLM(dict(FILES, autostart=True)).autostart)
        self.assertFalse(VLM(dict(FILES, autostart=False)).autostart)

    def test_creating_it_loads_nothing(self):
        vlm = VLM(dict(FILES))
        self.assertEqual(vlm.state()["status"], "off")
        self.assertIsNone(vlm.pid())


if __name__ == "__main__":
    unittest.main()
