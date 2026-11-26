"""Deterministic stand-ins for the three models.

These are not throwaway test doubles; they are the main instrument of the
project. Because their output is a pure function of the input and their speed
is a parameter (`rtf`), you can:

- run the whole system in CI with no GPU and no downloads,
- reproduce a concurrency bug exactly,
- ask "what happens when ASR is 2x slower than real time?" by editing a YAML
  number instead of finding a slower machine.

Every pipeline feature should work against the fakes before it meets a real model.
"""

from __future__ import annotations

import time
import zlib

import numpy as np

from s2st.registry import register
from s2st.types import Audio, TimedWord, Transcript, Translation


@register("asr", "fake")
class FakeASR:
    """Emits `words_per_second` words per second of audio: w0 w1 w2 ...

    The transcript depends only on the input duration, so a streaming version
    fed the first N seconds must produce a prefix of the full answer. That
    property is what M3's stabilization tests will lean on.
    """

    def __init__(
        self, sample_rate: int = 16_000, words_per_second: float = 2.5, rtf: float = 0.0
    ) -> None:
        self.sample_rate = sample_rate
        self.words_per_second = words_per_second
        self.rtf = rtf

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        if audio.sample_rate != self.sample_rate:
            raise ValueError(f"expected {self.sample_rate} Hz, got {audio.sample_rate} Hz")
        time.sleep(self.rtf * audio.duration_s)
        n_words = int(audio.duration_s * self.words_per_second)
        return Transcript(" ".join(f"w{i}" for i in range(n_words)), language or "und")


@register("translator", "fake")
class FakeTranslator:
    """Word-for-word and monotonic: w3 -> w3_en. Source/target alignment is trivial to check."""

    def __init__(self, seconds_per_word: float = 0.0) -> None:
        self.seconds_per_word = seconds_per_word

    def translate(self, text: str, source_language: str, target_language: str) -> Translation:
        words = text.split()
        time.sleep(self.seconds_per_word * len(words))
        out = " ".join(_tag(w, target_language) for w in words)
        return Translation(out, source_language, target_language)


def _tag(word: str, language: str) -> str:
    """w3 -> w3_en; trailing punctuation stays at the end: w7. -> w7_en."""
    core = word.rstrip(".,;:!?")
    return f"{core}_{language}{word[len(core) :]}"


@register("translator", "fake_reorder")
class FakeReorderingTranslator:
    """Like `fake`, but reverses word order inside each clause (between , ; : . ! ?).

    A stand-in for language pairs with strong reordering (verb-final into
    verb-medial): translating half a clause gives a different answer from
    translating the whole clause, so commit points matter, as with real models.
    """

    def __init__(self, seconds_per_word: float = 0.0) -> None:
        self.seconds_per_word = seconds_per_word

    def translate(self, text: str, source_language: str, target_language: str) -> Translation:
        words = text.split()
        time.sleep(self.seconds_per_word * len(words))
        out, clause = [], []
        for w in words:
            clause.append(w)
            if w[-1] in ".,;:!?":
                out += _reverse_clause(clause, target_language)
                clause = []
        out += _reverse_clause(clause, target_language)
        return Translation(" ".join(out), source_language, target_language)


def _reverse_clause(clause: list[str], language: str) -> list[str]:
    if not clause:
        return []
    punct = clause[-1][len(clause[-1].rstrip(".,;:!?")) :]
    cores = [w.rstrip(".,;:!?") for w in clause][::-1]
    tagged = [f"{c}_{language}" for c in cores]
    tagged[-1] += punct
    return tagged


@register("tts", "fake")
class FakeTTS:
    """One faded tone burst per word, pitch derived from the word.

    Output duration is proportional to the word count, so "how long until the
    listener has heard word k" is a meaningful, exact question.
    """

    def __init__(
        self,
        sample_rate: int = 24_000,
        seconds_per_word: float = 0.25,
        gap_s: float = 0.05,
        rtf: float = 0.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.seconds_per_word = seconds_per_word
        self.gap_s = gap_s
        self.rtf = rtf

    def synthesize(self, text: str, language: str) -> Audio:
        words = text.split()
        if not words:
            return Audio(np.zeros(0, dtype=np.float32), self.sample_rate)
        n = round(self.seconds_per_word * self.sample_rate)
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01).astype(np.float32)
        gap = np.zeros(round(self.gap_s * self.sample_rate), dtype=np.float32)
        chunks: list[np.ndarray] = []
        for word in words:
            # crc32, not hash(): Python salts hash() per process, which would break determinism.
            freq = 200.0 + (zlib.crc32(word.encode()) % 400)
            chunks += [(0.2 * fade * np.sin(2 * np.pi * freq * t)).astype(np.float32), gap]
        audio = Audio(np.concatenate(chunks), self.sample_rate)
        time.sleep(self.rtf * audio.duration_s)
        return audio


# --- Tone speech: a deterministic "language" for streaming tests -----------------------------

TONE_BASE_HZ = 400.0
TONE_STEP_HZ = 25.0
TONE_WORD_S = 0.24
TONE_GAP_S = 0.06


def tone_word_text(k: int) -> str:
    """Tone-speech vocabulary: w0 w1 w2 w3, w4 w5 w6 w7. w8 ... (k % 8: 3 -> ',', 7 -> '.')."""
    return f"w{k}" + ("," if k % 8 == 3 else "." if k % 8 == 7 else "")


def tone_speech(
    words: list[int | None],
    sample_rate: int = 16_000,
    word_s: float = TONE_WORD_S,
    gap_s: float = TONE_GAP_S,
    pause_s: float = 0.6,
    amplitude: float = 0.3,
) -> Audio:
    """Synthesize tone speech: word k is a burst at 400 + 25k Hz; None is a pause.

    Decoded by `FakeToneASR`, so a test knows exactly what was "said" and when.
    """
    n = round(word_s * sample_rate)
    t = np.arange(n, dtype=np.float32) / sample_rate
    fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.005).astype(np.float32)
    gap = np.zeros(round(gap_s * sample_rate), dtype=np.float32)
    pause = np.zeros(round(pause_s * sample_rate), dtype=np.float32)
    chunks: list[np.ndarray] = []
    for k in words:
        if k is None:
            chunks.append(pause)
            continue
        freq = TONE_BASE_HZ + TONE_STEP_HZ * k
        chunks += [(amplitude * fade * np.sin(2 * np.pi * freq * t)).astype(np.float32), gap]
    return Audio(np.concatenate(chunks) if chunks else np.zeros(0, np.float32), sample_rate)


@register("asr", "fake_tones")
class FakeToneASR:
    """Decodes `tone_speech`. Behaves like a streaming-relevant ASR, deterministically:

    - prefix-consistent: more audio never changes a complete word;
    - word timestamps: implements the WordTimestampASR capability;
    - an unstable tail: a burst cut by the end of the buffer is still decoded,
      but wrongly (as w<k>x) until enough of it is heard, so successive
      hypotheses disagree on the last word exactly as real ones do.
    """

    def __init__(
        self, sample_rate: int = 16_000, rtf: float = 0.0, min_word_fraction: float = 0.9
    ) -> None:
        self.sample_rate = sample_rate
        self.rtf = rtf
        self.min_word_fraction = min_word_fraction

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        words, lang = self.transcribe_words(audio, language)
        return Transcript(" ".join(w.text for w in words), lang)

    def transcribe_words(
        self, audio: Audio, language: str | None = None
    ) -> tuple[list[TimedWord], str]:
        if audio.sample_rate != self.sample_rate:
            raise ValueError(f"expected {self.sample_rate} Hz, got {audio.sample_rate} Hz")
        time.sleep(self.rtf * audio.duration_s)
        x = audio.samples
        hop = self.sample_rate // 100  # 10 ms frames
        n_frames = len(x) // hop
        if n_frames == 0:
            return [], language or "und"
        frames = x[: n_frames * hop].reshape(n_frames, hop)
        active = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) > 0.02
        words: list[TimedWord] = []
        i = 0
        while i < n_frames:
            if not active[i]:
                i += 1
                continue
            j = i
            while j < n_frames and active[j]:
                j += 1
            seg = x[i * hop : j * hop]
            spectrum = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            freq = np.argmax(spectrum) * self.sample_rate / len(seg)
            k = max(0, int(round((freq - TONE_BASE_HZ) / TONE_STEP_HZ)))
            heard = (j - i) / 100
            complete = j < n_frames or heard >= TONE_WORD_S * self.min_word_fraction
            text = tone_word_text(k) if complete else f"w{k}x"
            if heard >= 0.05:  # shorter is a click, not a word
                words.append(TimedWord(text, i / 100, j / 100))
            i = j
        return words, language or "und"
