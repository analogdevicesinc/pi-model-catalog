"""Live mode's window records, and the stitcher that turns overlapping windows of token ids into one
transcript.

The firmware decodes a long recording as overlapping 15 s windows, each carrying at most 10 s of
audio, and appends one 512-byte record per window to its output (arm/app/wh_live.h, LR_*): the
window's first mel frame and length, why decoding stopped, its time, and its token ids. Windows
overlap by design, so consecutive records transcribe the same speech twice; Stitcher merges them
on token ids, which is what the two windows actually have in common, and commits no further than a
later window confirms.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

# The record layout, mirroring arm/app/wh_live.h (LR_*, WH_LIVE_R_*) word for word.
L = SimpleNamespace(
    LR={
        "LR_SEQ": 0, "LR_FRAME_LO": 1, "LR_FRAME_HI": 2, "LR_FRAMES": 3, "LR_SPEECH": 4,
        "LR_FLAGS": 5, "LR_STOP": 6, "LR_MS": 7, "LR_NTOK": 8,
        "LR_G_MIN": 9, "LR_G_P10": 10, "LR_G_P50": 11, "LR_G_P90": 12, "LR_G_MAX": 13,
        "LR_G_ABOVE": 14, "LR_G_THRESH": 15, "LR_GMAX": 16, "LR_SAT": 17, "LR_PEAK": 18,
        "LR_TUNE": 19, "LR_G_CYC": 20, "LR_G_FRESH": 21,
        "LR_TOKENS": 22,
        "LR_WORDS": 128,
    },
    LIVE_REC_FLAGS={
        "speech": 1 << 0,    # the voice-activity gate passed this window
        "trunc": 1 << 1,     # more ids than the record holds; the rest are not in it
        "gap": 1 << 2,       # this window does not abut the previous decoded record's
        "dropped": 1 << 3,   # the gate rejected it: statistics filled, no tokens, never stitched
        "closed": 1 << 4,    # a dropped record ending an utterance
    },
    LIVE_SRC={"ch4": 1, "ch5": 2, "mean": 3},
)
REC_WORDS = L.LR["LR_WORDS"]
REC_TOKENS = REC_WORDS - L.LR["LR_TOKENS"]
_TOKENIZER = None

# WH_DEC_STOP_* (arm/app/wh_engine.h), for LR_STOP.
STOP_EOT, STOP_CAP, STOP_REPEAT, STOP_UNSET = 0, 1, 2, 0xFFFFFFFF
STOP_NAMES = {STOP_EOT: "eot", STOP_CAP: "cap", STOP_REPEAT: "repeat", STOP_UNSET: "unset"}

# The PDM gain field is unsigned 8.4, so 0x10 is unity.
GAIN_UNITY = 0x10


def gain_db(code: int) -> float:
    """A PDM gain code as decibels over unity. 0x10 is 0.0 dB and 0xFFF is +48.2 dB."""
    import math

    return round(20.0 * math.log10(max(1, int(code)) / GAIN_UNITY), 1)

JUNK_RUNAWAY_ABOVE = 100    # frames of speech under which a decode that hit the step cap is junk
JUNK_DENSITY_TPS = 8.0      # ids per second of speech; English reads 2.5 to 4
JUNK_DENSITY_ABOVE = 50     # frames of speech under which the density rule uses the count below
JUNK_SHORT_NTOK = 8         # ids from under JUNK_DENSITY_ABOVE frames: a cough as a sentence
JUNK_REPEAT_RUN = 3         # back-to-back repeats of one n-gram that make a window a loop
JUNK_REPEAT_N = 8           # the widest n-gram the repetition rule looks for
JUNK_COMPRESSION = 2.4      # zlib ratio of the decoded text, Whisper's own threshold
# Whisper's silence hallucinations, checked only on a window with little speech in it. Compared
# after stripping and case-folding, and a window is junk when its whole text is one of them.
JUNK_PHRASES = ("thank you.", "thank you", "thanks for watching.", "thanks for watching",
                "you", ".", "subtitles by the amara.org community", "bye.")
# Ids held back from a commit when the window before ended on the decoder's repetition rule. The
# loop it cut is in that window's tail, so the next window is given the chance to transcribe the
# same audio again before any of it is published.
REPEAT_HOLD = 4


def _ngram_loop(ids: tuple[int, ...]) -> bool:
    """Whether the ids end in one n-gram repeated back to back JUNK_REPEAT_RUN times or more.

    Back to back, and not "anywhere in the window": three sayings of " the" spread through ten seconds is English, and three sayings in a row is a
    decoder that came off the rails. The device's own rule covers periods 1 to 4 and stops the
    loop; this catches the wider ones it lets run."""
    for n in range(1, JUNK_REPEAT_N + 1):
        if len(ids) < n * JUNK_REPEAT_RUN:
            break
        for start in range(len(ids) - n * JUNK_REPEAT_RUN + 1):
            block = ids[start:start + n]
            if all(ids[start + k * n:start + (k + 1) * n] == block
                   for k in range(1, JUNK_REPEAT_RUN)):
                return True
    return False


def judge(rec: LiveRecord, text: str | None = None) -> tuple[str, ...]:
    """Why this record is not worth stitching, by rule name, or an empty tuple.

    `text` is the record's own ids decoded; it is fetched from the tokenizer when it is not given
    and there is something to decode. A record with no statistics (one built by hand rather than
    read off a device) is judged on what it does carry."""
    if rec.dropped:
        # Not a judgement at all: the gate rejected the window before any pipeline ran, `dropped`
        # already says so, and a page that read it out of a list called junk would show a rate as
        # a failure. The two are kept apart, here and on the record.
        return ()
    if not rec.tokens:
        return ()
    why: list[str] = []
    above = rec.gate.above if rec.gate is not None else None
    # HOW LONG SOMEBODY SPOKE, which is what the runaway and density rules are about, and which
    # `above` does NOT measure. `above` counts frames louder than the gate's threshold, and that
    # threshold is RELATIVE: p10 plus a margin, which sits at or above a speech window's own 90th
    # percentile. So it counts the loudest few percent of frames, it measures loudness rather
    # than duration, and it is small for exactly the speech that is quiet at the microphone,
    # which is a person at normal distance rather than a loudspeaker held next to the board.
    #
    # MEASURED on a live session's own records: taken as seconds of speech, `above` puts the
    # windows carrying the most words at 7 to 68 ids a second, and a density rule over it junks
    # thirteen of them, the thirteen richest windows of the session. What reaches the page is
    # then the scraps of 2 to 7 ids that survive, a transcript of random words. The same
    # windows measured against LR_SPEECH, where the detected speech ENDS, run 0.1 to 5.2 ids a
    # second, which is English, and none is junked.
    #
    # LR_SPEECH is an upper bound on the span, because it assumes the speech began at the window's
    # start. That can only make the rate lower, so every junk verdict below is one a rule over
    # `above` would also reach, and the cases the rule is for still land: a window decoded out of
    # silence publishes no LR_SPEECH at all, and 41 ids from 5 s of speech is still 8.2 a second.
    # The case it gives up is a cough late in an otherwise silent window, which the gate already
    # has to pass first and which the phrase and repetition rules below still see.
    dur = rec.speech if rec.speech else above
    if above is not None:
        if rec.stop == STOP_CAP and (dur or 0) < JUNK_RUNAWAY_ABOVE:
            why.append("runaway")
        # Density, with one extra condition: a window has to have emitted
        # JUNK_SHORT_NTOK ids before the rate is held against it. Without it the two halves of
        # the rule step the wrong way at their boundary, because below JUNK_DENSITY_ABOVE frames
        # the rule is a count of 8 and just above it the rate condemns 5 ids from half a second.
        # The extra condition only ever makes the rule less aggressive, and every case the rule
        # is for still lands: 41 ids from 5 s of speech, 8 ids from a cough, and a window decoded
        # out of silence with the gate off.
        if len(rec.tokens) >= JUNK_SHORT_NTOK and (
                (dur or 0) < JUNK_DENSITY_ABOVE
                or len(rec.tokens) / (max(dur or 0, 1) / 100.0) > JUNK_DENSITY_TPS):
            why.append("density")
    if _ngram_loop(rec.tokens):
        why.append("repeat")
    if text is None:
        text = tokenizer().decode(list(rec.tokens), skip_special=True)
    body = text.strip()
    if body:
        packed = len(zlib.compress(body.encode("utf-8", "replace")))
        if packed and len(body) / packed > JUNK_COMPRESSION:
            why.append("compression")
        # "Little speech" is duration here too, for the reason above: a quiet person saying
        # "thank you" is not whisper's silence hallucination of it. Silence still lands, because
        # a window decoded out of silence publishes no LR_SPEECH and falls back to `above`.
        if (dur is None or dur < JUNK_RUNAWAY_ABOVE) and body.lower() in JUNK_PHRASES:
            why.append("filler")
    return tuple(dict.fromkeys(why))

# Where two windows do not abut, the frames between them were never decoded. Joining the text across
# that seam would read as continuous speech, so the transcript marks it.
GAP_MARK = " ... "

# A run of ids this long, shared between the tail of one window and the head of the next, is taken
# as the overlap. One id in common is weak evidence: " the" ends a great many windows. The whole
# tentative tail matching is accepted at any length, because a new window that re-transcribes all of
# the previous one leaves nothing to argue about.
MIN_ALIGN = 2
# The shortest interior run that is allowed to anchor a join. Longer than MIN_ALIGN because a run
# found inside the tail has no positional prior holding it up: see interior_anchor().
INTERIOR_MIN = 3
# The same, in WORDS, which is what the joins match on. Two normalized words are far more
# distinctive than three ids, of which one is so often a comma.
INTERIOR_MIN_WORDS = 2
# How far into the new window an interior run may start, in words. The head's first words answer
# to the audio the two windows share; a run found deeper in the head is a later occurrence of a
# common pair (" and the", " in the"), and anchoring on it drops every word between the two
# matches. MEASURED over 85 LibriSpeech test-clean recordings of 30 to 60 s of continuous speech
# (12,473 words, the replay schedule, host programs): 7.88% word error rate with this bound
# against 8.65% with the frame-range limit alone, and 6.89% for the same utterances one at a time.
INTERIOR_HEAD_WORDS = 4
# Windows whose starts are closer than this heard the same audio from the same place: the warm-up
# grows its first window from frame 0 before it slides. The newer one replaces the older rather
# than being joined to it, because nothing of the older is outside the newer.
SUPERSEDE_FRAMES = 20
# Words held back from a commit when the window before ended on the decoder's repetition rule: the
# loop it cut sits in that window's last words.
HOLD_WORDS = 2
# The frame ranges bound the search. A window whose overlap is a tenth of its frames cannot
# plausibly share nine tenths of its ids with the previous one, and an alignment that claimed it
# would merge away a genuine repeat. The slack is generous because speech is not spread evenly
# across a window: a window can be silent for its first half and dense in its second.
OVERLAP_SLACK = 2.0
OVERLAP_PAD = 8



def _signed(word: int) -> int:
    return word - (1 << 32) if word >> 31 else word



@dataclass(frozen=True)
class GateStats:
    """The seven gate words of one record: the shape of the window's frame sums, and the threshold
    it was judged against. One decade of mean mel power is GATE_DECADE sum units, so p90 - p10 in
    decades is how far the loud part of the window sat above the room (wh_gate.h 1)."""

    min: int
    p10: int
    p50: int
    p90: int
    max: int
    above: int
    thresh: int

    @property
    def spread(self) -> int:
        """How far the window's loudest frame sat above its own floor."""
        return self.max - self.p10

    @property
    def margin(self) -> int:
        """The distance the threshold was set above the floor for this window. What a page draws
        the threshold tick against, and what says whether a verdict was close."""
        return self.thresh - self.p10

    @property
    def speech_s(self) -> float:
        """Seconds of the window above the threshold. Mel frames are 10 ms."""
        return round(self.above / 100.0, 2)

    def as_dict(self) -> dict:
        return {"min": self.min, "p10": self.p10, "p50": self.p50, "p90": self.p90,
                "max": self.max, "above": self.above, "thresh": self.thresh,
                "spread": self.spread, "margin": self.margin, "speech_s": self.speech_s}


@dataclass(frozen=True)
class LiveRecord:
    """One window of the live stream: the mel frames it covers, what the gate made of it, and the
    raw ids it emitted.

    A RECORD CARRYING NO IDS IS A NORMAL RECORD. `dropped` says the gate rejected the
    window and no pipeline ran, and the statistics are filled all the same. Everything after
    `over_cap` is absent on a record built by hand rather than read off a device, and absent is
    what it stays: as_dict() leaves out a field the record does not carry instead of publishing a
    zero for it."""

    seq: int
    frame: int
    frames: int
    speech: int
    flags: int
    stop: int
    ms: int
    ntok: int
    tokens: tuple[int, ...]
    over_cap: bool = False   # LR_NTOK claimed more ids than the record can carry
    gate: GateStats | None = None
    gmax: float | None = None    # LR_GMAX, the pre-quantisation window max in the log10 domain
    sat: int | None = None       # LR_SAT, int8 rail hits over the window's 80 x F elements
    peak4: int | None = None     # LR_PEAK, largest sample the PDM interrupt saw since the last one
    peak5: int | None = None
    gain4: int | None = None     # LR_TUNE, the gain codes and source in force for this window
    gain5: int | None = None
    src: int | None = None
    cycles: int | None = None    # LR_G_CYC, DWT cycles the gate itself cost
    fresh: int | None = None     # LR_G_FRESH [15:0], loud frames no earlier window covered
    voiced: int | None = None    # LR_G_FRESH [31:16], the voiced ones among them
    junk: tuple[str, ...] = ()   # why this record is telemetry only (judge)

    @property
    def end(self) -> int:
        """One past the last mel frame of the window: it covers [frame, end)."""
        return self.frame + self.frames

    @property
    def has_speech(self) -> bool:
        return bool(self.flags & L.LIVE_REC_FLAGS["speech"])

    @property
    def truncated(self) -> bool:
        return bool(self.flags & L.LIVE_REC_FLAGS["trunc"]) or self.over_cap

    @property
    def gap(self) -> bool:
        return bool(self.flags & L.LIVE_REC_FLAGS["gap"])

    @property
    def dropped(self) -> bool:
        """The gate rejected this window: statistics filled, no ids, no pipeline. Never stitched,
        and never counted as activity (wh_live.h, WH_LIVE_R_DROPPED)."""
        return bool(self.flags & L.LIVE_REC_FLAGS["dropped"])

    @property
    def closed(self) -> bool:
        """A dropped record that ends an utterance: the device will not decode any frame before
        this window's end again, so an open tail is final (wh_live.h WH_LIVE_R_CLOSED)."""
        return bool(self.flags & L.LIVE_REC_FLAGS["closed"])

    @property
    def usable(self) -> bool:
        """Whether this window belongs in the transcript at all."""
        return not self.dropped and not self.junk

    @property
    def stop_name(self) -> str:
        return STOP_NAMES.get(self.stop, str(self.stop))

    @property
    def src_name(self) -> str | None:
        if self.src is None:
            return None
        return next((n for n, v in L.LIVE_SRC.items() if v == self.src), str(self.src))

    def as_dict(self) -> dict:
        """The engineer's view of one window. The ids are left out: a page shows text, and 106 raw
        ids per record would be the bulk of the event stream for nothing."""
        out: dict = {"seq": self.seq, "frame": self.frame, "frames": self.frames, "ms": self.ms,
                     "speech_frames": self.speech, "speech": self.has_speech, "gap": self.gap,
                     "truncated": self.truncated, "stop": self.stop_name,
                     "tokens": len(self.tokens), "dropped": self.dropped,
                     "closed": self.closed, "junk": list(self.junk)}
        if self.ntok != len(self.tokens):
            out["ntok"] = self.ntok      # the device claimed more ids than the record could hold
        if self.gate is not None:
            out["gate"] = self.gate.as_dict()
        if self.gmax is not None:
            out["gmax"] = round(self.gmax, 4)
        for name in ("sat", "peak4", "peak5", "gain4", "gain5", "cycles", "fresh", "voiced"):
            if getattr(self, name) is not None:
                out[name] = getattr(self, name)
        if self.src is not None:
            out["src"] = self.src_name
        if self.gain4 is not None:
            out["gain4_db"] = gain_db(self.gain4)
        if self.gain5 is not None:
            out["gain5_db"] = gain_db(self.gain5)
        return out


def _f32(word: int) -> float:
    """LR_GMAX is float32 bits in a uint32 word, not a number the device rounded for the host."""
    return struct.unpack("<f", struct.pack("<I", word & 0xFFFFFFFF))[0]


def record_from_words(seq: int, body: list[int], cap_tokens: int) -> LiveRecord:
    """A record from the words of its slot. `cap_tokens` is the header's rec_tokens.

    An LR_NTOK above the cap is a device defect, and the ids it claims are not in the slot to be
    read: the count is clamped to what the record can hold and the record is marked truncated, so
    a reader downstream sees a short window rather than ids from the next record's words."""
    g = lambda name: int(body[L.LR[name]])  # noqa: E731
    s = lambda name: _signed(g(name))       # noqa: E731
    ntok = g("LR_NTOK")
    n = max(0, min(ntok, cap_tokens))
    start = L.LR["LR_TOKENS"]
    peak, tune = g("LR_PEAK"), g("LR_TUNE")
    rec = LiveRecord(seq=seq,
                     frame=(g("LR_FRAME_HI") << 32) | g("LR_FRAME_LO"),
                     frames=g("LR_FRAMES"), speech=g("LR_SPEECH"), flags=g("LR_FLAGS"),
                     stop=g("LR_STOP"), ms=g("LR_MS"), ntok=ntok,
                     tokens=tuple(int(x) for x in body[start:start + n]),
                     over_cap=ntok > cap_tokens,
                     gate=GateStats(min=s("LR_G_MIN"), p10=s("LR_G_P10"), p50=s("LR_G_P50"),
                                    p90=s("LR_G_P90"), max=s("LR_G_MAX"), above=g("LR_G_ABOVE"),
                                    thresh=s("LR_G_THRESH")),
                     gmax=_f32(g("LR_GMAX")), sat=g("LR_SAT"),
                     peak4=peak & 0xFFFF, peak5=(peak >> 16) & 0xFFFF,
                     gain4=tune & 0xFFF, gain5=(tune >> 12) & 0xFFF, src=(tune >> 24) & 0x3,
                     cycles=g("LR_G_CYC"), fresh=g("LR_G_FRESH") & 0xFFFF,
                     voiced=g("LR_G_FRESH") >> 16)
    return replace(rec, junk=judge(rec))


def tokenizer() -> Any:
    """The Whisper tokenizer (whisper_tiny_e8.tokenizer, from weights/tokenizer/), loaded once."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from whisper_tiny_e8 import tokenizer as tk

        _TOKENIZER = tk.load()
    return _TOKENIZER


@dataclass
class Chunk:
    """Committed ids from one window, and whether a seam opens in front of them."""

    ids: tuple[int, ...]
    seq: int = 0
    gap_before: bool = False


@dataclass
class StitchUpdate:
    """What one record did to the transcript.

    `method` says how the join was made: first (nothing to join to), align (the two windows agreed
    on `overlap` ids at the seam), anchor (they agreed on a run inside both sequences instead),
    keep (they agreed on nothing, so the older window was committed whole), seam (the windows do
    not abut), silence (the new window emitted nothing), pause (the device reported silence past
    the tail's own audio), break (a restart), tail (the session ended and the tentative ids were
    committed as they stood).

    Sharing the older window's ids out in proportion to the audio the newer one did not cover
    assumes they are spread evenly across ten seconds, and MEASURED on silicon that throws away
    most of every short window."""

    method: str
    committed: tuple[int, ...] = ()
    tentative: tuple[int, ...] = ()
    overlap: int = 0
    revised: int = 0     # tentative ids this record replaced with its own version
    gap: bool = False


# ---- words, for alignment ------------------------------------------------------------------
# Two windows that heard the same speech do not always WRITE it the same way. MEASURED on a live
# session: windows 2 to 4 wrote the count as "One, two, three, four, five", window 5 heard the same
# audio and wrote "1, 2, 3, 4", and the two share no id but the comma. Punctuation alone does the
# same thing, "3, 4" against "3. 4". A join over raw ids finds nothing there, falls through to
# `keep`, and publishes the count twice. So the joins match WORDS: casefolded, stripped of
# punctuation, and with a digit string read as the number word it stands for. The committed text is
# still the model's own ids, untouched; only the question "is this the same speech" is asked of
# the normalized form.
_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
          "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _number_word(digits: str) -> str:
    """"7" -> "seven", "42" -> "fortytwo", "100" -> "hundred"; anything else is left as digits."""
    n = int(digits)
    if n < 20:
        return _UNITS[n]
    if n < 100:
        return _TENS[n // 10] + (_UNITS[n % 10] if n % 10 else "")
    return "hundred" if n == 100 else digits


def _key(text: str) -> str:
    """One word as the joins compare it: casefolded, letters and digits only, digits as words."""
    k = "".join(ch for ch in text.casefold() if ch.isalnum())
    return _number_word(k) if k.isdigit() and len(k) <= 3 else k


def word_spans(ids: list[int]) -> tuple[list[str], list[int]]:
    """The words of `ids` as (keys, starts): `starts[w]` is the id index word w begins at, with a
    sentinel len(ids) at the end, so the ids of word w are ids[starts[w]:starts[w + 1]].

    A word begins at an id whose piece starts with a space, or at a letter or digit that follows
    punctuation, which is how "4.5.6" becomes three words. Punctuation attaches to the word before
    it. A piece that carries no letter or digit at all never starts a word, so a leading comma
    joins the first real word rather than becoming a word of its own."""
    tok = tokenizer()
    keys: list[str] = []
    starts: list[int] = []
    text = ""
    prev_piece = ""
    for i, t in enumerate(ids):
        piece = tok.decode([t], skip_special=True)
        alnum = any(ch.isalnum() for ch in piece)
        new = alnum and (not starts or piece[:1].isspace()
                         or (prev_piece and not prev_piece[-1:].isalnum()
                             and piece[:1].isalnum()))
        if new:
            if starts:
                keys.append(_key(text))
            starts.append(i)
            text = piece
        elif starts:
            text += piece
        prev_piece = piece or prev_piece
    if starts:
        keys.append(_key(text))
    else:
        starts = [0] if ids else []
        keys = [""] if ids else []
    return keys, starts + [len(ids)]


def trailing_loop(keys: list[str]) -> int:
    """Where a window's words start going round again, or len(keys) if they do not.

    A loop is the window's last words restating a run of at least two words that already
    appeared earlier in the same window, allowing the very last word to be cut short: "the music
    came nearer, and a yearer. The music came near" loops from the second "the music". The
    earliest such start is returned, which drops the whole restatement and nothing before it."""
    n = len(keys)
    for p in range(1, n - 1):
        for i in range(0, p):
            m = n - p
            if i + m > p:              # the restatement must follow what it restates
                continue
            if keys[p:p + 2] != keys[i:i + 2]:
                continue
            ok = all(keys[p + d] == keys[i + d] for d in range(m - 1))
            last, ref = keys[n - 1], keys[i + m - 1]
            if ok and (last == ref or (last and ref.startswith(last))):
                return p
    return n


def overlap_tokens(tail: list[int], head: list[int], limit: int) -> int:
    """The longest run of ids that ends `tail` and begins `head`, at most `limit` long.

    The longest match is the conservative choice in both directions. Committed text is tail minus
    the match, so a longer match commits less and leaves more open to revision; and the text on
    screen is tail + head[match:] either way, so no id is dropped by taking it. A repeated phrase
    is where the difference shows: with a tail of A B C A B C and a head of A B C X, the three-id
    match is the one that keeps the second A B C open for the next window to confirm."""
    top = min(limit, len(tail), len(head))
    for k in range(top, 0, -1):
        if tail[len(tail) - k:] == head[:k]:
            return k
    return 0


def interior_anchor(tail: list[int], head: list[int], limit: int,
                    least: int = INTERIOR_MIN) -> tuple[int, int] | None:
    """Where the two windows agree, when the seam match failed: (index in tail, index in head).

    `overlap_tokens` only tries suffix-of-tail against prefix-of-head, which is the right test
    when both windows heard the same speech across the seam. It finds nothing when the older
    window transcribed audio the newer one did not hear, or stopped early, or ended in the
    window-end repetition the decoder falls into: the ids they share then sit INSIDE both
    sequences rather than at their edges. At a 2.4 s hop that is the common case, not an edge
    case.

    MEASURED on silicon: a tail of "But I think we will not" met a head of "I think it was a".
    They share "I think", at tail[1:3] and head[0:2], and nothing at the seam.

    BOTH indices matter. Committing tail[:i] and then keeping the whole head shows head[:j] as
    well, which re-transcribes the audio tail[:i] just committed, so the page draws the phrase
    twice. The head is taken from j.

    Longest run wins, then the LATEST start in the tail, which commits the least and leaves the
    most open to the next window: the same direction overlap_tokens takes. `least` is 3 rather
    than MIN_ALIGN because a run found inside both sequences has no positional prior holding it
    up, and two ubiquitous ids match by accident."""
    best: tuple[int, int, int] | None = None
    top = min(len(tail), len(head))
    for m in range(top, least - 1, -1):
        for i in range(0, len(tail) - m + 1):
            run = tail[i:i + m]
            for j in range(0, min(limit, len(head) - m) + 1):
                if head[j:j + m] == run:
                    if best is None or m > best[2] or (m == best[2] and i < best[0]):
                        best = (i, j, m)
                    break
            if best is not None:
                return best[0], best[1]
    return None


# A window shorter than the encoder's 1,000 frames is an utterance window: it runs from the
# anchor before its speech to the end of what was heard (arm/app/wh_live.c WH_LIVE_SPAN_MAX).
UTTERANCE_FRAMES = 1000
EDGE_WORDS = 3           # how near the tail's end and the head's start a lone shared word must be


def edge_word(tail: list, head: list) -> int | None:
    """How many of the tail's words to commit when a single word is all the two windows share,
    and it sits where the join would be: among the tail's last EDGE_WORDS and the head's first
    EDGE_WORDS. The head's words in front of it stand for the tail's words in front of it, one for
    one. The latest match in the tail wins, which commits the most of the older window's words
    the newer one did not hear."""
    for i in range(len(tail) - 1, max(-1, len(tail) - 1 - EDGE_WORDS), -1):
        for j in range(min(EDGE_WORDS, len(head))):
            if tail[i] == head[j]:
                return max(0, i - j)
    return None


FUZZY_MIN_WORDS = 2      # words of the tail suffix the head has to share, in order
FUZZY_SHARE = 0.6        # and the share of that suffix they have to be
FUZZY_SKIP = 2           # words at the head's start it may pass over as a cut fragment


def _lcs_first(a: list, b: list) -> tuple[int, int, int]:
    """(length of the longest common subsequence of a and b, and the indices in a and in b of
    its first word)."""
    n, m = len(a), len(b)
    t = [[0] * (m + 1) for _ in range(n + 1)]
    for x in range(n - 1, -1, -1):
        for y in range(m - 1, -1, -1):
            t[x][y] = t[x + 1][y + 1] + 1 if a[x] == b[y] else max(t[x + 1][y], t[x][y + 1])
    x = y = 0
    while x < n and y < m:
        if a[x] == b[y]:
            return t[0][0], x, y
        if t[x + 1][y] >= t[x][y + 1]:
            x += 1
        else:
            y += 1
    return t[0][0], n, m


def fuzzy_anchor(tail: list, head: list) -> tuple[int, int] | None:
    """Where the tail's end reappears at the head's start, allowing the decoder to have heard a
    word differently: (index in tail, index in head), or None.

    interior_anchor needs a run of words both windows wrote identically, and one misheard word
    in the middle of a short overlap breaks every run. MEASURED on silicon, a count:
    the tail "four, five, six, seven, A, nine" met a head "seven, eight, nine, ten", nothing
    matched as a run, and the older window was committed whole in front of the newer one:
    "seven a nine seven eight nine ten". Here the EARLIEST tail suffix that the head's opening
    words contain as a subsequence, mostly, is where the two meet, and the head is taken from its
    first shared word."""
    for i in range(len(tail) - FUZZY_MIN_WORDS + 1):
        a = tail[i:]
        m, x, j = _lcs_first(a, head[:len(a) + FUZZY_SKIP])
        if m >= FUZZY_MIN_WORDS and m >= FUZZY_SHARE * len(a) and j <= FUZZY_SKIP:
            return i + x, j       # a tail word before the first shared one is committed, not lost
    return None


def overlap_limit(head_len: int, overlap_frames: int, frames: int) -> int:
    """How many ids of the new window its frame range allows to be shared with the previous one."""
    if frames <= 0 or overlap_frames <= 0:
        return 0
    share = min(1.0, overlap_frames / frames)
    return min(head_len, int(head_len * share * OVERLAP_SLACK) + OVERLAP_PAD)


COMMIT_SLACK = 2.0     # ids are not spread evenly over a window, so allow for the lumpiness
COMMIT_PAD = 4         # and for a short tail, where the proportion alone rounds to nothing


def commit_cap(tail_len: int, hop_frames: int, frames: int) -> int:
    """The most ids of the tail a new window may commit, from the audio that LEFT the window.

    `overlap_limit` bounds what the two windows may SHARE; this bounds what they may commit. Every commit here is final, so committing a span the
    new window also covers publishes it twice: once now and once when the new window's own tail
    is committed later. Only the `hop_frames` of audio that fell out of the window is safe, and
    the ids answering to it are about `hop_frames / frames` of the tail.

    The slack is what keeps this a SAFETY RAIL rather than the mechanism. Tighter than 2.0 and it
    starts biting when the token match was right, and the ids it refuses to commit are discarded
    rather than kept, so they are lost: MEASURED on the clip below, the shipped 10 s configuration
    holds at 4.84% for 2.0 and above and degrades to 9.68% at 1.5 and 20.97% at 1.0.

    It matters more the more the windows overlap, which is exactly where low latency lives. At the
    shipped 10 s window and 238 frame hop a tail commits about a quarter of itself and the token
    match usually agrees. At a 6 s window and an 84 frame hop only a seventh is new, and a token
    match that fails there would commit the whole tail: MEASURED on the 45.7 s clip, a 19 id
    window committed 29 ids and the transcript said "my position was too terrible atchetson who
    had been herangying the mob" twice.
    """
    if frames <= 0:
        return tail_len
    share = min(1.0, max(0, hop_frames) / frames)
    return min(tail_len, int(tail_len * share * COMMIT_SLACK) + COMMIT_PAD)


class Stitcher:
    """Overlapping windows of raw ids into one transcript.

    The state is a list of committed chunks and one tentative tail, which is the ids of the last
    record. A new record commits the part of the tail it does not re-transcribe and becomes the
    tail itself. Committed ids are never touched again; the tail is where revision happens, and
    the caller shows it as provisional."""

    def __init__(self, gap_mark: str = GAP_MARK, words: Any = None) -> None:
        self.gap_mark = gap_mark
        # How a window's ids are split into the words the joins compare. word_spans() by
        # default; a splitter that treats each id as a word runs the join GEOMETRY (align,
        # anchor, keep and the commit rules) without the tokenizer and its normalization.
        self._words = words or word_spans
        self.chunks: list[Chunk] = []
        self.tail: tuple[int, ...] = ()
        self.updates: list[StitchUpdate] = []
        self._prev: LiveRecord | None = None
        self._tail_seq = 0
        self._tail_gap = False
        self._paused = False      # a pause committed the tail since the last decoded window
        # The tail is a window's words from an anchor on, not the whole window: its first words
        # re-transcribed audio already committed. A window from the same start cannot supersede
        # it then, because superseding takes the new window whole and draws those words again.
        self._trimmed = False

    # ---- the merge --------------------------------------------------------------------------
    def add(self, rec: LiveRecord) -> StitchUpdate:
        prev, tail = self._prev, list(self.tail)
        update = self._join(prev, tail, rec)
        self._prev = rec
        self.updates.append(update)
        return update

    def _join(self, prev: LiveRecord | None, tail: list[int], rec: LiveRecord) -> StitchUpdate:
        head = list(rec.tokens)
        if prev is None or not tail:
            # Nothing to merge against: the ring starts here, or the last window was silent.
            # A window that starts past the last one's end is a gap, UNLESS a pause committed the
            # tail in between: then the frames between them were silence the device judged, and
            # drawing a seam at every pause would put a gap mark between every two sentences.
            gap = rec.gap or (prev is not None and rec.frame > prev.end and not self._paused)
            self._paused = False
            self._set_tail(rec, head, gap or self._tail_gap)
            return StitchUpdate("first", tentative=tuple(head), gap=gap)

        if not head:
            # A window that emitted nothing cannot revise the window before it. Committing the
            # tail as it stands is the one answer that neither retracts text nor duplicates it.
            done = self._commit(tail)
            self._set_tail(rec, [], rec.gap)
            return StitchUpdate("silence", committed=done, gap=rec.gap)

        overlap_frames = min(prev.end, rec.end) - max(prev.frame, rec.frame)
        if rec.gap or overlap_frames <= 0:
            # The windows do not abut. Both transcribe their own speech and there is nothing in
            # common to align on, so the tail is whole and the seam is drawn in front of the head.
            done = self._commit(tail)
            self._set_tail(rec, head, True)
            return StitchUpdate("seam", committed=done, tentative=tuple(head), gap=True)

        # THE SAME START: the newer window heard everything the older one did, from the same
        # place, and more. The warm-up does this for its first several windows, growing from
        # frame 0. Nothing of the older window lies outside the newer one, so there is nothing to
        # commit and nothing to join: the newer transcription replaces it. MEASURED, a live
        # session's first two windows said "One, one, two, three" and "One, two, three"; joining
        # them committed the stutter, and superseding lets the second window correct the first.
        if 0 <= rec.frame - prev.frame < SUPERSEDE_FRAMES and not self._trimmed:
            self._set_tail(rec, head, False)
            return StitchUpdate("supersede", tentative=tuple(head), revised=len(tail))

        # Everything below matches WORDS (word_spans), and maps what it finds back to ids.
        tk, ts = self._words(tail)
        hk, hs = self._words(head)
        nt = len(tk)
        limit = overlap_limit(len(hk), overlap_frames, rec.frames)
        k = overlap_tokens(tk, hk, limit)
        hold = HOLD_WORDS if prev.stop == STOP_REPEAT else 0
        if k >= MIN_ALIGN or (k and k == nt):
            done = self._commit(tail[:ts[max(0, nt - max(k, hold))]])
            self._set_tail(rec, head, False)
            return StitchUpdate("align", committed=done, tentative=tuple(head), overlap=k)

        # The seam match failed. Before anything else, look for the shared run INSIDE both
        # sequences: a window that straddles the start of an utterance, or that stopped early at
        # a pause, or that ended in the decoder's window-end repetition, has its agreement with
        # the next window somewhere other than the seam.
        at = interior_anchor(tk, hk, min(limit, INTERIOR_HEAD_WORDS), least=INTERIOR_MIN_WORDS)
        if at is not None:
            i, j = at
            done = self._commit(tail[:ts[max(0, min(i, nt - hold))]])
            # FROM j, NOT FROM 0. head[:j] re-transcribes the audio tail[:i] has just been
            # committed for, and keeping it would draw that phrase twice.
            self._set_tail(rec, head[hs[j]:], False)
            self._trimmed = j > 0
            return StitchUpdate("anchor", committed=done, tentative=tuple(head[hs[j]:]),
                                revised=len(tail) - ts[i])

        at = fuzzy_anchor(tk, hk)
        if at is not None:
            i, j = at
            done = self._commit(tail[:ts[max(0, min(i, nt - hold))]])
            self._set_tail(rec, head[hs[j]:], False)
            self._trimmed = j > 0
            return StitchUpdate("fuzzy", committed=done, tentative=tuple(head[hs[j]:]),
                                revised=len(tail) - ts[i])

        # Nothing the two windows say is the same, even as words. COMMIT THE TAIL WHOLE, less its
        # last words when the window ended on the repetition rule.
        #
        # Whole, because the other answer lost words: sharing the tail out in proportion to the
        # audio the new window does not cover assumes ids are spread evenly across ten seconds,
        # and they are not. MEASURED on a recorded silicon session that path
        # committed "But I think I We The ... The I I think I actually" out of windows that had
        # said "But I think we will not", "I think it was a", "We will just write Jan.", "The same
        # end of the". An insertion is a better failure than a deletion, on a screen and in a WER.
        #
        # NOT less the held words. Holding them here drops real speech: the
        # head shares nothing with the tail, so a held word is never heard again, and MEASURED on
        # a spoken count, the window that said "10." ended on the repetition rule, the next was
        # silence, and holding two words of a one-word tail lost the last number. With the joins
        # matching words, `keep` is left for windows that genuinely do not overlap, which is not
        # where junk at a window's right edge comes from: that comes through `align` and
        # `anchor`, and both hold. The commit bound applies: a join that found nothing at
        # all is the case it exists for.
        # One word in the right place, for utterance windows (shorter than the encoder's): the
        # newer window starts at a pause inside the older one, so a word the older window ended
        # on and the newer one opens with is the same word, and the words in front of it in the
        # newer window replace the older window's words just before it. MEASURED on silicon, a
        # count: the closing re-anchor heard "eight, nine, ten" as "A, nine, 10." against "four,
        # five, six, seven, eight, nine", shared only "nine", and committing the older window
        # whole drew "8, 9. A, 9, 10." A split by frame position loses words
        # on LibriSpeech, where a window's words are not spread evenly over its audio.
        if prev.frames < UTTERANCE_FRAMES and rec.frames < UTTERANCE_FRAMES:
            at = edge_word(tk, hk)
            if at is not None:
                done = self._commit(tail[:ts[at]])
                self._set_tail(rec, head, False)
                return StitchUpdate("edge", committed=done, tentative=tuple(head), overlap=1,
                                    revised=len(tail) - ts[at])
        cap = commit_cap(len(tail), rec.frame - prev.frame, prev.frames)
        done = self._commit(tail[:min(cap, ts[max(0, nt - k)])])
        self._set_tail(rec, head, False)
        return StitchUpdate("keep", committed=done, tentative=tuple(head), overlap=k, revised=0)

    def pause(self, rec: LiveRecord | None = None) -> StitchUpdate | None:
        """Commit the tail because the device says the audio after it held no speech.

        A dropped record is the device's own verdict on a window, so the phrase left open at the
        end of an utterance settles during the pause instead of sitting there until somebody
        speaks again.

        It settles only once the silence is past the tail's own audio. A dropped window OVERLAPS the
        window before it, by about three quarters at the running hop, so one dropped window does
        not mean the tail's speech is over: it means the gate did not find enough speech in a
        range that is mostly the same audio. Committing on that closes the tail while a later
        window is still going to transcribe the same seconds, and because those windows overlap,
        the device's own gap flag does not fire either (it compares the new window's start against
        the last DECODED window's end, and with a 2.4 s hop the new start is still behind it). The
        result is the phrase twice with nothing marking the seam. MEASURED on silicon, that is
        where "my position was too terrible too terrible" came from.

        So the tail settles when the dropped window begins at or after the end of the window the
        tail came from, which at the running hop is four or so consecutive dropped windows: a real
        pause, not one quiet window in the middle of a sentence. Or at once, when the device marks
        the record closed: firmware that only decodes windows holding new speech says so on the
        first dropped window after an utterance, and nothing will transcribe those seconds again.

        None when there is nothing open, so a silent room does not fill the update log with empty
        commits once a second."""
        if not self.tail:
            return None
        if rec is not None and self._prev is not None and rec.frame < self._prev.end \
                and not rec.closed:
            return None
        done = self._commit(list(self.tail))
        self.tail = ()
        self._paused = True
        update = StitchUpdate("pause", committed=done)
        self.updates.append(update)
        return update

    def finish(self) -> StitchUpdate:
        """Commit the tentative tail: no further window will revise it.

        THE LAST TAIL IS THE ONE NOBODY CHECKED. Every other window's text is confirmed, corrected
        or replaced by the window after it, and this one has no window after it. It is also the
        most likely to be wrong, because the decoder's window-end behaviour is where it repeats
        itself, and a window the repetition rule CUT ends in exactly the loop the rule was cutting.

        So when the last record stopped on that rule, or ran out of steps inside one, and its
        words end by going round again, the restatement is dropped rather than published.
        MEASURED on silicon: a 30 s sample ended "The music came nearer, and a yearer. The music
        came near", where the last five words were the decoder going round again and no later
        window existed to replace them.

        Only the restatement, found as words, and not a fixed four ids. The decoder ends almost
        every window on the repetition rule, so a fixed hold fires on nearly every session and eats
        its last real words. MEASURED on the board, counting one to ten: the last window said
        "six seven eight ten", the hold dropped "eight ten", and the count ended at seven in three
        of six sessions. A tail that does not go round again is committed whole."""
        tail = list(self.tail)
        before = len(tail)
        if self._prev is not None and self._prev.stop in (STOP_REPEAT, STOP_CAP) and tail:
            keys, starts = self._words(tail)
            tail = tail[:starts[trailing_loop(keys)]]
        done = self._commit(tail)
        self.tail = ()
        update = StitchUpdate("tail", committed=done, revised=before - len(tail))
        self.updates.append(update)
        return update

    def seam(self) -> StitchUpdate:
        """Commit the tail and open a seam in front of whatever comes next.

        This is what a caller does when LivePoll.restarted is set. The records before a restart
        and the records after it are different runs whose frame indices both start at zero, so
        joining them on frame ranges would place two pieces of speech that never met."""
        done = self._commit(list(self.tail))
        self.tail = ()
        self._prev = None
        self._tail_gap = True
        update = StitchUpdate("break", committed=done, gap=True)
        self.updates.append(update)
        return update

    def _commit(self, ids: list[int]) -> tuple[int, ...]:
        if ids:
            self.chunks.append(Chunk(tuple(ids), seq=self._tail_seq, gap_before=self._tail_gap))
            self._tail_gap = False
        return tuple(ids)

    def _set_tail(self, rec: LiveRecord, ids: list[int], gap: bool) -> None:
        self._trimmed = False     # the tail is the whole of the window it came from
        self.tail = tuple(ids)
        self._tail_seq = rec.seq
        self._tail_gap = gap or self._tail_gap

    # ---- the text ---------------------------------------------------------------------------
    @property
    def committed_ids(self) -> list[int]:
        return [i for chunk in self.chunks for i in chunk.ids]

    @property
    def tentative_ids(self) -> list[int]:
        return list(self.tail)

    def segments(self) -> list[dict]:
        """Committed text, one entry per window, each saying whether a seam opens before it.

        Decoded cumulatively rather than chunk by chunk: Whisper ids are byte-level, so a character
        can begin in one window's last id and end in the next window's first, and decoding the
        chunks apart would turn it into two replacement characters."""
        tok = tokenizer()
        out: list[dict] = []
        ids: list[int] = []
        prev = ""
        for chunk in self.chunks:
            ids += list(chunk.ids)
            cur = tok.decode(ids, skip_special=True)
            piece = cur[len(prev):] if cur.startswith(prev) else tok.decode(list(chunk.ids),
                                                                           skip_special=True)
            prev = cur if cur.startswith(prev) else prev
            out.append({"seq": chunk.seq, "gap_before": chunk.gap_before, "text": piece})
        if out:
            out[0]["text"] = out[0]["text"].lstrip()
        return out

    @property
    def committed_text(self) -> str:
        parts: list[str] = []
        for seg in self.segments():
            text = seg["text"]
            if seg["gap_before"] and parts:
                parts.append(self.gap_mark)
                text = text.lstrip()          # the mark carries the spacing across the seam
            parts.append(text)
        return "".join(parts)

    @property
    def tentative_text(self) -> str:
        if not self.tail:
            return ""
        tok = tokenizer()
        whole = tok.decode(self.committed_ids + list(self.tail), skip_special=True)
        done = tok.decode(self.committed_ids, skip_special=True)
        text = whole[len(done):] if whole.startswith(done) else tok.decode(list(self.tail),
                                                                          skip_special=True)
        return text.lstrip() if not self.chunks else text

    @property
    def text(self) -> str:
        committed = self.committed_text
        tentative = self.tentative_text
        if committed and tentative and self._tail_gap:
            return committed + self.gap_mark + tentative.lstrip()
        return committed + tentative

    def as_dict(self) -> dict:
        return {"text": self.text, "committed": self.committed_text,
                "tentative": self.tentative_text, "segments": self.segments(),
                "committed_ids": self.committed_ids, "tentative_ids": self.tentative_ids}

