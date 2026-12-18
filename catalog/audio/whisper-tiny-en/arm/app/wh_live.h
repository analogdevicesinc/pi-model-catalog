/* wh_live: the device -> host channel for live-microphone mode (WH_BOOT_LIVE).
 *
 * Not frozen, but python/whisper_base_e8/link.py mirrors it word for word, so a field added on
 * one side has to be added on the other in the same change. The only edit live
 * mode makes to a frozen file is the append of WH_BOOT_LIVE (bit 9) in wh_result.h.
 *
 * A replay run publishes once, when it ends; live mode publishes forever. R_TOKENS and the token
 * buffer hold one window's ids, and the per-stage cycle buckets are exhaustive and non-overlapping
 * for one pipeline pass, so either of them accumulated over unbounded windows loses its meaning.
 * The result block keeps describing the run as a whole and the per-window stream gets this block
 * and a ring of its own.
 *
 * SWD carries it: MEASURED, a board record shows result_block_reads 10 over a 4.10 s run that
 * includes the 1.37 s encoder, so debug reads get through while the pipeline and the NPU are busy.
 * The host polls this 16-word header, compares L_SEQ against its own cursor and reads only what is
 * new. At the MEASURED 1,204 ms per decoded window the 32-record ring is 38.5 s of
 * slack before the oldest unread record is overwritten. A gated-out window publishes a record too,
 * so a silent room publishes one per hop floor and the slack is 8.0 s at the 0.25 s floor, which is
 * the figure to quote against the 250 ms host poll.
 *
 * The 8 KiB at the bottom of SRAM0 is the repo-wide publishing area (wh_result.h). Live mode takes
 * the next unclaimed 128 bytes and nothing else:
 *
 *   0x02000000   256 B  WH_STAGER_CTRL_ADDR   reserved for a host stager
 *   0x02001000   256 B  WH_RES_ADDR           64 words, device -> host
 *   0x02001100    64 B  WH_BOOT_CTRL_ADDR     16 words, host -> device
 *   0x02001200    64 B  WH_STAGE_CTRL_ADDR    16 words, PSRAM staging handshake
 *   0x02001300  2048 B  WH_TOKENS_ADDR        512 token ids, device -> host
 *   0x02001B00   512 B  WH_ENG_BLOCK_ADDR     128 words, the engine block (wh_engine.h)
 *   0x02001D00    64 B  WH_LIVE_BLOCK_ADDR    16 words, this block, device -> host
 *   0x02001D40    64 B  WH_LIVE_TUNE_ADDR     16 words, the tune block, host -> device
 *   0x02001D80    64 B  WH_SD_BLOCK_ADDR      16 words, the card block (platform/wh_sd.h)
 *   0x02001DC0   576 B  still unclaimed
 *   0x02002000          SRAM0 arena origin (platform/wh_mem.h)
 *
 * The address is WH_ENG_BLOCK_ADDR + WH_ENG_BLOCK_WORDS * 4, computed rather than written out, so
 * growing the engine block moves this one instead of overlapping it; the tune block follows this
 * one the same way. The _Static_asserts at the bottom check both ends against the symbols the other
 * headers define, so a collision is a compile error wherever this file is included.
 *
 * One direction per block, which is what keeps the cache story short. The device writes this block
 * and the host reads it, apart from the single L_CTRL word; the host writes the tune block and the
 * device only reads it. A block the device also wrote would need clean-invalidate and a rule about
 * which words it owns, which is what L_CTRL has to carry (wh_live.c::live_ctrl).
 *
 * The record ring is kilobytes, so it comes out of the SRAM0 arena at run time and this header
 * publishes its address and capacity (L_RING_ADDR, L_RING_CAP, L_REC_WORDS). The host multiplies
 * rather than assuming a layout, which is what lets the ring be resized with no host change. At the
 * MEASURED SRAM0 high-water of 6,121,984 of 6,283,264 B, 161,280 B are free and the ring wants
 * 16,384.
 *
 * The seqlock. The host reads over SWD while the device writes, with no handshake either way, so a
 * read that caught half of record n and half of record n+32 has to be detectable rather than
 * prevented. Every record carries its own sequence number at word 0 and the writer follows one
 * order, always:
 *
 *   1. LR_SEQ = WH_LIVE_SEQ_WRITING            (0; the slot is now visibly not a record)
 *   2. __DSB()
 *   3. the body: frame range, counts, flags, statistics, token ids
 *   4. __DSB(), wh_cache_publish() over the record
 *   5. LR_SEQ = the record's sequence number   (>= 1, monotonic, never reused)
 *   6. __DSB(), wh_cache_publish() over LR_SEQ
 *   7. L_SEQ = the same number, published last of all
 *
 * The host reads it backwards: seq0 = LR_SEQ; WH_LIVE_SEQ_WRITING means the slot is mid write, so
 * skip it and come back. Otherwise read the body, then re-read LR_SEQ. The record is intact if and
 * only if the two reads agree; a disagreement means the ring lapped under the reader and the record
 * is discarded, never partially decoded. Word 0 is the sequence and not the frame index for exactly
 * this reason: the word that gates the read has to be the one the writer touches first and last.
 *
 * L_SEQ is the cursor and LR_SEQ is the guard. L_SEQ says how many records have ever been
 * published, so the host knows how many to read; LR_SEQ says whether the bytes it just read belong
 * together. A host that trusted L_SEQ alone would read a slot the device had begun to reuse.
 *
 * A record carries no text. The device publishes raw token ids and the mel frame range they came
 * from; the host stitches windows into a transcript. The tokenizer is 51,865 entries of host data,
 * and overlapping windows have to be merged against each other rather than concatenated. Frame
 * ranges are what makes the merge possible: two records whose ranges overlap describe the same
 * speech twice.
 *
 * A window the gate rejected publishes a record too, with its statistics filled, LR_NTOK = 0,
 * LR_STOP = WH_DEC_STOP_UNSET, LR_MS = 0 and WH_LIVE_R_DROPPED set: those statistics are the
 * evidence for whether the threshold is in the right place, and a counter that only goes up says
 * nothing about how close the call was. The consequences, all of them:
 *
 *   L_SEQ       counts every record and is the host's cursor.
 *   L_WINDOWS   counts decoded windows only, so it sits below L_SEQ in a quiet room.
 *   L_DROPPED   windows the gate rejected. L_SEQ == L_WINDOWS + L_DROPPED holds.
 *   WH_LIVE_R_GAP  means frames between this window and the previous decoded one were never
 *               decoded. The gap reference advances on decoded records only, so a run of dropped
 *               records leaves the seam where the audio actually went untranscribed.
 *   the host    must not stitch a dropped record, and must not read a poll holding only dropped
 *               records as activity: that is a heartbeat with numbers attached, not a window.
 *
 * Under WH_LIVE_C_GATE_OFF every window is decoded and WH_LIVE_R_DROPPED is never set, but
 * WH_LIVE_R_SPEECH is still set from the same rule, so one gate-off session gives the A/B: the
 * records without WH_LIVE_R_SPEECH are the ones the gate would have dropped.
 *
 * The host-liveness watchdog. Live mode has no end of its own: WH_LIVE_C_STOP is the only exit and
 * it is a word the host writes, so a host that dies takes the exit with it, the board stays in live
 * mode, its OSPI traffic blocks background SWD reads, and the recovery is a SETOOLS reflash. The
 * guard has to be on the device, because nothing else is still running. T_ALIVE in the tune block is
 * a word the host bumps on every poll; if it has not changed for T_ALIVE_MS the device leaves live
 * mode by itself exactly as if WH_LIVE_C_STOP had been served, publishing WH_LIVE_STATE_TIMEOUT
 * instead of WH_LIVE_STATE_STOPPED, returning WH_STAGE_OK and letting app.c publish the normal
 * result block with the session totals. A run that ended this way is finished rather than faulted,
 * and the state word is what separates it from one the operator stopped.
 *
 * 15 s (WH_LIVE_HOST_TIMEOUT_MS), against python/whisper_base_e8/live.py as it polls: POLL_S is 0.25 s, so a healthy
 * host writes 60 times inside the window; QUIET_S is the budget after which the host declares the
 * device stalled, and the device has to be the more patient of the two or the board gives up before
 * the host has decided anything is wrong; the MEASURED pipeline is 1,204 ms per window and OSPI
 * traffic can block SWD for part of it, so the timeout covers twelve consecutive windows of a host
 * getting nothing through. The deadline is tested between windows only, because a window in the
 * pipeline owns the core, so the real exit is up to one window later. T_ALIVE_MS retunes it between
 * 2 s and 120 s without a flash, and it cannot be turned off: off is the behaviour that ends in a
 * reflash.
 *
 * The first deadline starts when capture starts, not at the first keepalive. A board that comes up
 * in live mode with no host at all is the case that wedges it, and a watchdog that arms only once a
 * host has been seen would sit there forever in exactly that case.
 *
 * The next reset is covered too. wh_result.h MEASURED that the boot-control block does not survive
 * an nRESET (it reads back as noise and B_MAGIC then fails to match), so an abandoned session
 * cannot re-arm WH_BOOT_LIVE by itself. That is a property of the SE boot path rather than of this
 * firmware, so wh_live.c also clears WH_BOOT_LIVE out of B_FLAGS once live mode is running: if the
 * block ever does survive a warm restart, the next boot comes up on the one-shot replay path, which
 * ends on its own and publishes a result block.
 */
#ifndef WH_LIVE_H
#define WH_LIVE_H

#include <stdint.h>

#include "wh_result.h"
#include "wh_engine.h"
#include "wh_gate.h"

/* The block. */
#define WH_LIVE_BLOCK_OFF    (WH_ENG_BLOCK_OFF + WH_ENG_BLOCK_WORDS * 4u)    /* 0x1D00 */
#define WH_LIVE_BLOCK_ADDR   (WH_HOST_BASE + WH_LIVE_BLOCK_OFF)
#define WH_LIVE_BLOCK_WORDS  16u
#define WH_LIVE_MAGIC        0x4C495645u   /* 'LIVE', high byte first, as WH_BOOT_MAGIC spells
                                            * 'HWBC'. Written last at init, as R_STATUS and E_MAGIC
                                            * are, so a half-built block is never read as a live
                                            * one.                                                */
#define WH_LIVE_SCHEMA       2u            /* per-record statistics, dropped records and the tune
                                            * block. The host refuses a schema it does not know. */

/* The record ring. */
#define WH_LIVE_REC_WORDS    128u  /* 512 B per record                                            */
#define WH_LIVE_RING_RECS    32u   /* 16,384 B; 38.5 s of host slack at the MEASURED 1,204 ms per
                                    * decoded window and 8.0 s in a silent room, where a dropped
                                    * window publishes one record per 0.25 s hop. The
                                    * device publishes L_RING_CAP, so a build that changes this
                                    * needs no host change.                                       */
#define WH_LIVE_RING_BYTES   (WH_LIVE_RING_RECS * WH_LIVE_REC_WORDS * 4u)

/* Header word indices, at WH_LIVE_BLOCK_ADDR. Explicitly numbered so a reordering edit is a
 * visible conflict, as wh_result.h and wh_engine.h number theirs. */
enum {
    L_MAGIC      = 0,   /* WH_LIVE_MAGIC, written last at init; 0 means live mode is not up.    */
    L_SCHEMA     = 1,   /* WH_LIVE_SCHEMA. The host refuses a block it does not understand.      */
    L_STATE      = 2,   /* WH_LIVE_STATE_*                                                       */
    L_SEQ        = 3,   /* records ever published, and the host's cursor: everything above its
                         * own saved value is new. Monotonic from 1, never reset, never reused,
                         * so "did I miss any" is a subtraction.                                 */
    L_HEARTBEAT  = 4,   /* bumped by the capture loop on every PCM block accepted. A still
                         * cursor beside a moving heartbeat says the device is alive and hearing
                         * nothing; neither moving says it is wedged. The two look identical
                         * from L_SEQ alone.                                                     */
    L_RING_ADDR  = 5,   /* SRAM address of record 0. 0 until the ring is allocated.              */
    L_RING_CAP   = 6,   /* records in the ring (WH_LIVE_RING_RECS)                               */
    L_REC_WORDS  = 7,   /* words per record (WH_LIVE_REC_WORDS). The record whose LR_SEQ is `s`
                         * is at L_RING_ADDR + ((s - 1) % L_RING_CAP) * L_REC_WORDS * 4, and the
                         * host does that arithmetic from these two words rather than from its own
                         * copy. Sequences start at 1 and slots at 0, so (s % cap) addresses the
                         * next record's slot, whose LR_SEQ guard then rejects every read.       */
    L_CTRL       = 8,   /* host -> device, the one word in this block the host writes
                         * (WH_LIVE_C_* below). Not in the boot-control block, because that is
                         * read once at t+110 ms, before the pipeline exists (wh_result.h), and a
                         * stop request has to be deliverable at any point in a run that does not
                         * end on its own. Everything else the host sends goes in the tune block,
                         * which needs no clean-invalidate because the device never writes it.  */
    L_WINDOWS    = 9,   /* windows decoded. It sits below L_SEQ whenever the gate
                         * has dropped a window, because a dropped window publishes a record
                         * too. L_SEQ == L_WINDOWS + L_DROPPED.                                 */
    L_DROPPED    = 10,  /* windows the voice-activity gate rejected. A rate, not an error, and
                         * each one has a record saying how close the call was.                 */
    L_PCM_OVER   = 11,  /* PCM ring overruns (wh_pcm_ring.overruns). Has to read 0: each one is
                         * audio captured and lost, a transcript with an unmarked hole in it.   */
    L_AUDIO_MS   = 12,  /* audio milliseconds captured since live mode started. Against a wall
                         * clock this is the capture side's real-time factor.                    */
    L_RC         = 13,  /* the negative code the live loop produced (WH_ENG_E_*, WH_AUDIO_E_*),
                         * or 0. Sticky on the first failure, not the latest, so a cascade does
                         * not bury what started it.                                             */
    L_HOP        = 14,  /* mel frames between window starts, as actually running. 100 = 1 s.     */
    L_TUNE       = 15,  /* the tune block's echo, device -> host. [19:0] the generation this
                         * device has applied, [31:20] the reject mask (WH_LIVE_TJ_*): one bit per
                         * parameter word that was out of range and was clamped. The host waits
                         * for the generation to come back before it reports a setting applied,
                         * and reads the mask by name.                                           */
    L_WORDS      = 16   /* 16 words exactly. A 17th word needs a second block, not a bigger one,
                         * and the tune block below is that second block.                        */
};

/* L_STATE. Monotonic apart from capture <-> decode, which alternate. Append only: the host maps
 * these numbers to names and a renumber reinterprets every published state. */
#define WH_LIVE_STATE_BOOT     0u   /* the block exists, the rings do not yet                     */
#define WH_LIVE_STATE_CAPTURE  1u   /* waiting for enough new mel frames to make a window         */
#define WH_LIVE_STATE_DECODE   2u   /* a window is in the pipeline                                */
#define WH_LIVE_STATE_STOPPED  3u   /* WH_LIVE_C_STOP was served; the run is finishing            */
#define WH_LIVE_STATE_FAULT    4u   /* the live loop gave up; L_RC says why                       */
#define WH_LIVE_STATE_TIMEOUT  5u   /* the host stopped refreshing T_ALIVE and the device left
                                     * live mode by itself. A finished run: the result block is
                                     * published exactly as for a stop, and L_RC is 0.          */

/* L_CTRL, host -> device. The device re-reads this word with the cache invalidated, exactly as
 * app.c re-reads the boot-control block, because the host wrote it over the debug AHB port. */
#define WH_LIVE_C_STOP      (1u << 0)  /* leave live mode after the window in flight, publish
                                        * WH_LIVE_STATE_STOPPED, and let app.c reach finish().
                                        * The one control a live run cannot do without: the other
                                        * way to end a run is a reset, which throws away the
                                        * result block the run was producing.                    */
#define WH_LIVE_C_GATE_OFF  (1u << 1)  /* decode every window, skipping the voice-activity gate.
                                        * For measuring the gate: L_DROPPED with it off and on,
                                        * over the same audio, is what the gate is worth. It is
                                        * the same thing as a threshold of WH_GATE_SUM_MIN, and
                                        * wh_gate_threshold() produces that value for "no
                                        * relative term and no absolute term".                   */

/* The tune block, host -> device, 16 words at WH_LIVE_TUNE_ADDR.
 *
 * A flash costs an MRAM write and a six-minute restage, so anything anyone might want to try on
 * the board is reachable without one: the gate margin, the absolute floor, the frames of speech a
 * window needs, both microphone gains, which channel feeds the PCM ring, the hop floor and the
 * host-liveness timeout. The header's last word is L_TUNE, the echo, because the echo has
 * to travel device -> host beside the header the host already polls; the microphone level
 * is per record in LR_PEAK, where a record's frame range says when it was heard.
 *
 * Reading it without tearing. Each parameter is one aligned 32-bit word, which is a single AHB
 * transfer from the probe and a single load on the M55, so no word tears on its own. Cross-word
 * consistency is the generation: the host writes words 3..10 first and bumps T_GEN in a separate
 * write afterwards. The device
 *   1. invalidates the block and reads g0 = T_GEN; if g0 == the generation it already applied, or
 *      0, it stops there;
 *   2. copies words 3..10 into locals;
 *   3. invalidates and reads g1 = T_GEN; if g1 != g0 it starts again, at most 4 times.
 * A host caught mid-write is seen as the old generation and skipped; a device that sees a new
 * generation has seen the whole of it. The read is a plain invalidate and not a clean-invalidate
 * because this core never writes the block after block_init() has zeroed and published it, so there
 * is no dirty line of its own to discard.
 *
 * T_ALIVE sits outside the generation protocol deliberately. It changes on every host poll and
 * means nothing except that the host was here; folding it in would make every keepalive re-apply
 * every parameter. It is read on its own, at the housekeeping tick.
 *
 * Out of range means clamped and said so, never silently ignored. Each word is validated on its
 * own: the value is clamped into range, the clamped value is applied, and the word's WH_LIVE_TJ_*
 * bit is set in L_TUNE's reject mask. The clamps are the ranges stated below and they are
 * deterministic, so a host that reads the mask knows what is in force; a record carries what it can
 * anyway (LR_TUNE for the gains and the source, LR_G_THRESH for the threshold that judged the
 * window, L_HOP for the hop). A block whose magic or schema is wrong applies nothing and sets
 * WH_LIVE_TJ_BLOCK. */
#define WH_LIVE_TUNE_OFF    (WH_LIVE_BLOCK_OFF + WH_LIVE_BLOCK_WORDS * 4u)   /* 0x1D40 */
#define WH_LIVE_TUNE_ADDR   (WH_HOST_BASE + WH_LIVE_TUNE_OFF)
#define WH_LIVE_TUNE_WORDS  16u
#define WH_LIVE_TUNE_MAGIC  0x54554E45u   /* 'TUNE' */
#define WH_LIVE_TUNE_SCHEMA 1u

enum {
    T_MAGIC      = 0,   /* WH_LIVE_TUNE_MAGIC, or the block is ignored entirely                  */
    T_SCHEMA     = 1,   /* WH_LIVE_TUNE_SCHEMA                                                   */
    T_GEN        = 2,   /* generation, bumped last and in its own write. 0 = never written, and
                         * the compile-time defaults stay in force.                              */
    T_ABS        = 3,   /* int32, WH_GATE_SUM_MIN..WH_GATE_SUM_MAX. The absolute floor, written
                         * as a raw two's complement word. WH_GATE_SUM_MIN is below the smallest
                         * sum an 80-bin column can make, so it means "no absolute term".        */
    T_MARGIN     = 4,   /* uint32, 0..WH_GATE_MARGIN_MAX. How far above the window's own p10 a
                         * frame has to sit, in sum units; 2,540 of them are one decade of mean
                         * mel power. 0 means "no relative term".                                */
    T_MIN_FRAMES = 5,   /* uint32, 1..the window's frames. Frames above the threshold before the
                         * window is worth decoding. 1 is one 10 ms frame, which is a click.     */
    T_GAIN4      = 6,   /* uint32, 1..0xFFF. PDM channel 4 gain, unsigned 8.4: 0x10 is unity.    */
    T_GAIN5      = 7,   /* uint32, 1..0xFFF. Channel 5.                                          */
    T_SRC        = 8,   /* uint32, WH_LIVE_SRC_*: which microphone feeds the PCM ring.           */
    T_HOP        = 9,   /* uint32, 10..1000 mel frames. The floor on the advance between window
                         * ends; the realised hop is whatever the pipeline allowed, and L_HOP
                         * publishes that.                                                       */
    T_ALIVE_MS   = 10,  /* uint32, 2,000..120,000 ms. The host-liveness timeout.                */
    T_ALIVE      = 11,  /* the keepalive. The host writes a different value on every poll; any
                         * change resets the deadline. Not part of the generation protocol.      */
    T_WARMUP     = 12,  /* uint32, WH_LIVE_WARMUP_MIN..the window's frames, or 0 for the
                         * default. Real mel frames the first window has to hold before it is
                         * decoded; the rest of that window is seeded silence. Read once, when
                         * the session opens, because the ring is seeded once.                   */
    T_TILT       = 13,  /* int32, WH_LIVE_TILT_MIN..127. How much louder, in int8 mel steps, a
                         * frame's low 40 mel bins must be than its top 30 on average for it to
                         * count as voiced (wh_live.c WH_LIVE_TILT_DEFAULT). WH_LIVE_TILT_MIN
                         * turns the test off. In the generation protocol like words 3..10, but
                         * written on its own because it does not sit next to them.             */
    T_WORDS      = 16   /* words 14..15 are reserved and ignored                                 */
};

/* Which of the two on-board microphones becomes the mono stream. Both are captured and both peaks
 * are published either way (LR_PEAK), so the choice can be made from evidence. */
#define WH_LIVE_SRC_CH4   1u
#define WH_LIVE_SRC_CH5   2u
#define WH_LIVE_SRC_MEAN  3u   /* the mean of the two, for the 3 dB of uncorrelated mic noise */

/* L_TUNE's reject mask, [31:20]: the parameter was out of range and was clamped. One bit per
 * word, so "which setting did the device not take literally" is answerable by name. Eleven of the
 * twelve bits are used and the generation keeps the low 20, which is a million tune writes in one
 * session against a host that bumps once per change. */
#define WH_LIVE_TJ_ABS        (1u << 0)
#define WH_LIVE_TJ_MARGIN     (1u << 1)
#define WH_LIVE_TJ_MIN_FRAMES (1u << 2)
#define WH_LIVE_TJ_GAIN4      (1u << 3)
#define WH_LIVE_TJ_GAIN5      (1u << 4)
#define WH_LIVE_TJ_SRC        (1u << 5)
#define WH_LIVE_TJ_HOP        (1u << 6)
#define WH_LIVE_TJ_ALIVE_MS   (1u << 7)
#define WH_LIVE_TJ_WARMUP     (1u << 9)
#define WH_LIVE_TJ_TILT       (1u << 10)
#define WH_LIVE_TILT_MIN      (-128)       /* T_TILT at this value turns the voicing test off    */
#define WH_LIVE_TJ_BLOCK      (1u << 8)   /* magic or schema wrong: nothing was applied */

#define WH_LIVE_TUNE_GEN_MASK     0x000FFFFFu
#define WH_LIVE_TUNE_REJECT_SHIFT 20u

/* Compile-time defaults, in force until the host writes a generation.
 *
 * The margin, 1,905 sum units = 0.75 decade of mean mel power. [PROJ], numpy model of the gate over
 * pure Gaussian noise: at 1, 2 and 4 LSB the max - p10 is 88, 484 and 640, so the margin is three
 * times the worst excursion a still room made. Speech at the microphone's own measured level still
 * puts 86 frames above it and read speech at a normal level 774, and a window that is 90 % speech
 * estimates its floor from the same p10, within 200 units of a silent window's.
 *
 * The threshold is max(p10 + margin, abs) and both halves are load bearing: the absolute term does
 * nothing in a room with speech in it and everything in a quiet one. With the relative term alone
 * it tracks the room's own noise downwards and a silent room clears it. MEASURED on silicon, a
 * quiet office gave p10 -9,344, threshold -7,439 and 624 of 1,000 frames above it, so every window
 * was decoded and the decoder looped on nothing: three minutes produced 518 characters of "I think
 * I'm going to take the next year" repeated.
 *
 * What separates the two is the level, not the count. MEASURED across one live run that held both,
 * the loudest frame of a silent window sat between -4,855 and -5,091 and the ninetieth percentile
 * of a window with speech in it between -1,664 and 0, with peaks past +2,700: no overlap, and about
 * two decades of mean mel power between them. -4,000 sits 0.34 decades above the loudest silence
 * seen and 0.65 below the quietest speech, and holds through the tune block on a running board
 * (silence 0 frames above and dropped, speech 58 to 725 frames above and 3
 * to 54 tokens). It is calibrated on these microphones at this gain, which is what T_ABS is for: a
 * louder room is governed by the relative term anyway, and a different rig moves it without a
 * flash. */
#define WH_LIVE_GATE_ABS_DEFAULT        (-4000)
#define WH_LIVE_GATE_MARGIN_DEFAULT     1905u
#define WH_LIVE_GATE_MIN_FRAMES_DEFAULT 8u   /* 80 ms. The absolute floor puts 0 frames above it in
                                              * a silent room, so the count is not what rejects
                                              * silence, and a single quiet word has to reach it
                                              * (MEASURED).                                       */
#define WH_LIVE_HOST_TIMEOUT_MS         15000u
#define WH_LIVE_HOST_TIMEOUT_MIN_MS     2000u
#define WH_LIVE_HOST_TIMEOUT_MAX_MS     120000u
#define WH_LIVE_HOP_MIN_FRAMES          10u
#define WH_LIVE_HOP_MAX_FRAMES          1000u
#define WH_LIVE_GAIN_MIN                1u
#define WH_LIVE_GAIN_MAX                0xFFFu   /* PDM_MAX_GAIN_CTRL, drivers/include/pdm.h */

/* The warm-up, 50 frames = 0.5 s: real audio the first window has to hold before it is worth
 * decoding, the rest of that window being seeded silence (wh_mel_seed_silence()).
 *
 * A short warm-up costs transcript quality on the first window. MEASURED, host, TOSA reference:
 * a 10 s window holding 1 s of real speech at its end transcribes "He hoped he
 * hoped that he hoped", and with the stop rules off it runs to 62 tokens of the same three words;
 * 2 s and 3 s are progressively less wrong and 5 s is clean and stops on EOT. The student was
 * distilled against encoder output with the pad tail trimmed, so it has no training signal for
 * pooled positions that are pad, and a warm-up window is pad at the front, the side whisper never
 * pads either.
 *
 * 50 is affordable because the host's joins supersede windows that grow from the same start rather
 * than joining them (python/whisper_base_e8/live.py): the first windows are all padded from frame 0, so each one's
 * transcription replaces the last one's instead of being committed, and a poor first guess from
 * half a second of audio is shown and then corrected. A 500-frame warm-up avoids that guess and
 * costs 6.0 s MEASURED from saying a word to seeing it. It is a quality knob rather than a
 * constant, which is why it is a tune word. */
#define WH_LIVE_WARMUP_DEFAULT          50u
#define WH_LIVE_WARMUP_MIN              20u   /* the gate's own min_frames: less cannot pass it */

/* Record word indices, at L_RING_ADDR + slot * WH_LIVE_REC_WORDS * 4.
 *
 * The statistics sit before the id array, not after it. Everything that reads a record derives the
 * id capacity as the words from LR_TOKENS to the end of the record: the static assert below,
 * python/whisper_base_e8/link.py, and python/whisper_base_e8/live.py's LiveHeader.rec_tokens, which computes it from
 * the L_REC_WORDS the device published so that a resized record needs no host change. Statistics
 * appended at the tail would leave all three true and all three wrong, failing only on a window
 * that emitted more than 106 ids, where the host would read statistics as token ids. Fixed fields
 * first and one variable-length array last is the layout those derivations assume. */
enum {
    LR_SEQ        = 0,  /* the record's sequence number, matching the L_SEQ it was published at.
                         * WH_LIVE_SEQ_WRITING while the body is being written. Written last and
                         * cleared first: the seqlock order above. The torn-read guard.         */
    LR_FRAME_LO   = 1,  /* first mel frame of the window, low 32 bits of the free-running frame  */
    LR_FRAME_HI   = 2,  /* index (wh_mel_ring.produced / wh_mel_frames_ready()). 64-bit because
                         * that counter is, and a live run has no end at which it would reset.   */
    LR_FRAMES     = 3,  /* mel frames in the window (1,000 at the 10 s window). The window is
                         * [LR_FRAME, LR_FRAME + LR_FRAMES); two records whose ranges overlap
                         * describe the same speech twice and the host merges them.              */
    LR_SPEECH     = 4,  /* speech frames: 1 + the index of the last frame above LR_G_THRESH, or 0
                         * if there was none (wh_gate_speech_frames). Where speech ends, not a
                         * count, and what the decoder's step cap reads.                         */
    LR_FLAGS      = 5,  /* WH_LIVE_R_*                                                           */
    LR_STOP       = 6,  /* WH_DEC_STOP_* (wh_engine.h): why the decode loop ended for this
                         * window, so a short one is never ambiguous about whether the model
                         * ended it or a rule did. WH_DEC_STOP_UNSET on a dropped window, which
                         * did not run the decoder at all.                                       */
    LR_MS         = 7,  /* wall milliseconds from window start to record publish. MEASURED, per
                         * window, not an average over the run. 0 on a dropped window.           */
    LR_NTOK       = 8,  /* token ids in LR_TOKENS. Capped at WH_LIVE_REC_TOKENS, and a window
                         * that emitted more sets WH_LIVE_R_TRUNC rather than publishing a count
                         * the ids do not back up. 0 on a dropped window.                        */

    /* The statistics, filled on every record, dropped ones included: a window that was not
     * decoded is the one whose numbers the operator most needs. */
    LR_G_MIN      = 9,  /* int32. The smallest frame sum in the window. wh_gate.h 1 has the
                         * conversion: mean log10 mel power = (S / 80 - 127) / 31.75, and one
                         * decade of mean power is 2,540 sum units.                              */
    LR_G_P10      = 10, /* int32. The 10th percentile of the frame sums, which is the room's own
                         * floor and what the relative threshold is built from.                  */
    LR_G_P50      = 11, /* int32. The median.                                                    */
    LR_G_P90      = 12, /* int32. The 90th percentile. p90 - p10 is the window's spread: [PROJ] a
                         * still room is under 350 and speech is thousands.                      */
    LR_G_MAX      = 13, /* int32. The largest frame sum.                                         */
    LR_G_ABOVE    = 14, /* uint32. Frames strictly above LR_G_THRESH, i.e. how much of the window
                         * the gate took for speech. Divided by 100 it is seconds.               */
    LR_G_THRESH   = 15, /* int32. The threshold this window was judged against, resolved from the
                         * tuning in force and the window's own p10, so the record explains its
                         * own verdict without the reader knowing the settings.                  */
    LR_GMAX       = 16, /* float32 bits, not a float: the pre-quantisation window max in the
                         * log10 domain, the one number that says which normalisation the
                         * encoder's input got. MEASURED 0.852..1.901 over 15 files of real
                         * speech (wh_mel.h); a microphone far below the corpus reads negative.  */
    LR_SAT        = 17, /* uint32. int8 rail hits in this window's 80 x F elements. The top rail
                         * while LR_GMAX > 0 and the bottom rail while it is under -4; the sign
                         * of LR_GMAX is what says which. MEASURED 1.634 % on the corpus.        */
    LR_PEAK       = 18, /* uint32. [15:0] the largest |sample| the PDM interrupt saw on channel 4
                         * since the previous record, [31:16] the same for channel 5. 32,768 fits
                         * 16 bits. The first record's span starts at wh_pdm_start(). This is the
                         * microphone's own level, before the front end touches it, and it is
                         * what a gain change has to move.                                       */
    LR_TUNE       = 19, /* uint32. The tuning in force for this window: [11:0] channel 4 gain,
                         * [23:12] channel 5 gain, [25:24] WH_LIVE_SRC_*, [31:26] 0. A record is
                         * then self-describing across a tuning session.                         */
    LR_G_CYC      = 20, /* uint32. DWT cycles spent in the gate: the energies copy, the histogram
                         * and the two passes. [PROJ] ~13k at 1,000 frames, and this is what
                         * checks that estimate on every window rather than once.                */

    LR_G_FRESH    = 21, /* uint32. [15:0] frames no earlier decoded window covered that are above
                         * LR_G_THRESH, [31:16] how many of those also have speech's spectral
                         * tilt (T_TILT). The second decides a decode in the utterance schedule,
                         * so a window a clap or a door did not get decoded for says so here:
                         * loud, and not voiced.                                                 */

    LR_TOKENS     = 22, /* WH_LIVE_REC_TOKENS raw ids. There is no tokenizer on the device.     */
    LR_WORDS      = 128 /* == WH_LIVE_REC_WORDS                                                  */
};

/* Raw ids per record: 106. Spelled as arithmetic over the record size rather than as a literal and
 * tied to LR_TOKENS by the static assert at the bottom, so the two cannot drift.
 *
 * Sized from the widest window measured, not the narrowest. The three samples ran 36, 32 and 54
 * tokens on silicon, so a record holding 55 would truncate any window of denser speech, and what a
 * truncated record loses is the window's tail: the freshest text, and the part the host's stitcher
 * needs to advance its committed cursor. 106 clears the widest window measured by 52, leaves the
 * whole ring at 16 KB and stays under the decoder's own WH_TOKEN_CAP of 512, so WH_LIVE_R_TRUNC
 * remains a real flag. A gated window's speech length bounds the decoder's step cap at
 * 4 + ceil(9 * sf / 200) + 8 <= 57 steps and so at most 53 emitted ids (wh_decoder.c), which leaves
 * only a gate-off window, where the cap does not apply, able to reach the flag. */
#define WH_LIVE_REC_TOKENS  (WH_LIVE_REC_WORDS - 22u)

/* LR_SEQ while the writer owns the slot. Zero, so a ring that has never been written reads as
 * "every slot is mid write", which a host correctly treats as "nothing to read yet". */
#define WH_LIVE_SEQ_WRITING  0u

/* LR_FLAGS. */
#define WH_LIVE_R_SPEECH  (1u << 0)  /* the voice-activity gate passed this window               */
#define WH_LIVE_R_TRUNC   (1u << 1)  /* the window emitted more than WH_LIVE_REC_TOKENS ids; the
                                      * ones past the cap are not in this record and are not
                                      * recoverable from it                                      */
#define WH_LIVE_R_GAP     (1u << 2)  /* this window does not abut the previous decoded record's:
                                      * frames between them were never decoded. The host draws the
                                      * seam rather than concatenating across it.                */
#define WH_LIVE_R_DROPPED (1u << 3)  /* the gate rejected this window: nothing was decoded, the
                                      * statistics are still filled, and LR_NTOK is 0. Never
                                      * stitched, and a poll that holds only these is a quiet
                                      * room rather than activity.                               */
#define WH_LIVE_R_CLOSED  (1u << 4)  /* on a dropped record: the utterance before it is over, and
                                      * no later window will decode any frame before this one's
                                      * end. The host commits its open tail here instead of
                                      * waiting for a dropped window past the tail's own audio.  */

/* Collision checks, a compile error in every translation unit that includes this header. The
 * block's address is arithmetic over two other headers' constants, and arithmetic that is never
 * checked is how two blocks end up sharing an address. */
_Static_assert(WH_LIVE_BLOCK_OFF >= WH_ENG_BLOCK_OFF + WH_ENG_BLOCK_WORDS * 4u,
               "the live block starts inside the engine block");
_Static_assert(WH_LIVE_BLOCK_OFF >= WH_TOKENS_OFF + WH_TOKEN_CAP * 4u,
               "the live block starts inside the token buffer");
_Static_assert(WH_LIVE_BLOCK_OFF >= WH_RES_OFF + WH_RES_WORDS * 4u,
               "the live block starts inside the result block");
_Static_assert(WH_LIVE_BLOCK_OFF >= WH_STAGE_CTRL_OFF + 16u * 4u,
               "the live block starts inside the staging handshake block");
_Static_assert(WH_LIVE_BLOCK_OFF + WH_LIVE_BLOCK_WORDS * 4u <= WH_HOST_AREA_BYTES,
               "the live block runs into the SRAM0 arena origin");
_Static_assert((WH_LIVE_BLOCK_OFF & 3u) == 0u, "the live block is not word aligned");
_Static_assert(L_WORDS == (int)WH_LIVE_BLOCK_WORDS, "the header outgrew its 16 words");
_Static_assert(LR_WORDS == (int)WH_LIVE_REC_WORDS, "a record outgrew WH_LIVE_REC_WORDS");
_Static_assert(WH_LIVE_REC_TOKENS == WH_LIVE_REC_WORDS - (uint32_t)LR_TOKENS,
               "WH_LIVE_REC_TOKENS and LR_TOKENS disagree about where the ids start");
_Static_assert(WH_LIVE_REC_TOKENS >= 72u,
               "a record holds fewer ids than the 36 tokens MEASURED for one 10 s window");

/* The tune block gets its own, because the live block's asserts say nothing about the 64 bytes
 * after it. The 32-byte alignment is load bearing: the device invalidates whole cache lines to
 * read this block, and a block that shared a line with something else would discard it. */
_Static_assert(WH_LIVE_TUNE_OFF == WH_LIVE_BLOCK_OFF + WH_LIVE_BLOCK_WORDS * 4u,
               "the tune block does not follow the live block");
_Static_assert(WH_LIVE_TUNE_OFF + WH_LIVE_TUNE_WORDS * 4u <= WH_HOST_AREA_BYTES,
               "the tune block runs into the SRAM0 arena origin");
_Static_assert((WH_LIVE_TUNE_OFF & 31u) == 0u, "the tune block is not cache-line aligned");
_Static_assert(T_WORDS == (int)WH_LIVE_TUNE_WORDS, "the tune block outgrew its 16 words");
_Static_assert(WH_LIVE_GATE_MARGIN_DEFAULT <= WH_GATE_MARGIN_MAX,
               "the default gate margin is outside the range the gate accepts");
_Static_assert(WH_LIVE_HOST_TIMEOUT_MS >= WH_LIVE_HOST_TIMEOUT_MIN_MS &&
               WH_LIVE_HOST_TIMEOUT_MS <= WH_LIVE_HOST_TIMEOUT_MAX_MS,
               "the default host timeout is outside the range the tune block accepts");

/* Build-time policy for a session the host does not attend. WH_LIVE_CTRL_DEFAULT is OR-ed into
 * every L_CTRL read, so a build can decode every window (WH_LIVE_C_GATE_OFF) without a host write.
 * WH_LIVE_HOST_WATCHDOG 0 drops the T_ALIVE deadline, for a run that ends when its recording does. */
#ifndef WH_LIVE_CTRL_DEFAULT
#define WH_LIVE_CTRL_DEFAULT   0u
#endif
#ifndef WH_LIVE_HOST_WATCHDOG
#define WH_LIVE_HOST_WATCHDOG  1
#endif

/* Called with each record as it is published to the ring, after its sequence word. The default
 * does nothing; an image whose host reads an output buffer instead of the ring defines it. */
void wh_live_record_out(const uint32_t *rec, uint32_t words);

#endif /* WH_LIVE_H */
