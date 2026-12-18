/* PDM microphone capture for the Alif Ensemble E8 DevKit: the two on-board mics into wh_pcm_ring.
 *
 * The DevKit-e8 carries two PDM microphones wired to PDM data/clock pair 2, which the controller
 * presents as audio channels 4 and 5 (board_defs.h BOARD_PDM_MIC_PDM_INPUT = 2). One data line
 * (PDM_D2_B on P5_4) carries both mics, sampled on opposite edges of one clock (PDM_C2_A on P6_7);
 * the controller splits them into the two halves of PDM_CH4_CH5_AUDIO_OUT. This driver brings up
 * the clocks and the pads, programs the channels, and owns the three PDM interrupt vectors.
 *
 * 1. Why this is not the pack's Driver_PDM.c
 *
 * Alif_CMSIS/Source/Driver_PDM.c is a one-shot capture driver and live mode is not a one shot.
 * Its warning handler copies into a linear user buffer, stops at transfer.total_cnt, and then
 * clears FIFO_ALMOST_FULL_IRQ_EN and calls back. Re-arming means calling Receive() again from the
 * callback, and the budget for that is what the FIFO holds: the FIFO is 8 sets deep, a set arrives
 * every 62.5 us at 16 kHz, and the warning fires at the watermark, so a handler that stops has
 * between 190 and 310 us to be re-armed before the next set is lost. A capture that has to be
 * restarted thousands of times per minute inside that window is a dropped-sample generator.
 *
 * Its error handler is worse for our purposes: pdm_error_detect_irq_handler() clears
 * FIFO_OVERFLOW_IRQ_EN and nothing ever sets it again, so after one overflow the run is blind to
 * every overflow that follows. Ours counts the overflow, flushes the FIFO and puts the enable
 * back.
 *
 * So this file uses the pack's low-level helpers (drivers/include/pdm.h, register accessors that
 * are all static inline) and the pack's register map (soc.h), and supplies its own handlers.
 * drivers/source/pdm.c is not compiled into this image and none of its three functions is called.
 *
 * 2. The clock, which is the one thing here that is not verified
 *
 * The PDM functional clock is 76M8_CLK, the 76.8 MHz oscillator output. Three gates sit between
 * it and the peripheral, and the third is the problem:
 *
 *   a. CLKCTL_PER_SLV->EXPMST0_CTRL[9] PDM_SEL selects the source: 0 = 76M8_CLK, 1 = the external
 *      AUDIO_CLK pin. Reset 0; this driver writes 0 and reads it back.
 *   b. CLKCTL_PER_SLV->EXPMST0_CTRL[8] PDM_CKEN gates the peripheral's clocks. Reset 0; this
 *      driver writes 1 and reads it back, which is what the pack's enable_pdm_periph_clk() does.
 *   c. 76M8_CLK itself is gated by CGU->CLK_ENA[24] CLK76P8M at 0x1A602014.
 *
 * (c) is where the pack does something this firmware cannot copy. Boards/Templates/Baremetal/
 * demo_pdm.c enables it through the Secure Enclave:
 *
 *      #if SOC_FEAT_CLK76P8M_CLK_ENABLE
 *          se_services_port_init();
 *          SERVICES_clocks_enable_clock(se_services_s_handle, CLKEN_HFOSCx2, true, &err);
 *      #endif
 *
 * and soc_features.h sets SOC_FEAT_CLK76P8M_CLK_ENABLE to 1 for the AE822FA0E5597 this image is
 * built for, so on this part the demo does make that call. SERVICES_clocks_enable_clock() is a
 * SERVICE_CLOCK_SET_ENABLE request marshalled over the MHU to the Secure Enclave
 * (se_services/source/services_host_clocks.c). This image links no SE services and no MHU driver,
 * and adding either would put an MHU mailbox and its interrupts into a single-threaded image whose
 * timing budget is already published.
 *
 * Established, from the pack and the SVD:
 *   CLKEN_HFOSCx2 is described in se_services/include/services_lib_api.h as "76.8MHz, double the
 *   frequency of HFOSC above". CGU->CLK_ENA[24] is named CLK76P8M, "Enable 76M8_CLK clock", in
 *   Debug/SVD/AE822FA0E5597BS0_CM55_HP_View.svd, where CLK_ENA's reset value is 0x7F33F7F1, whose
 *   bit 24 is 1; on a part that comes out of reset with the bit set, the SE call re-asserts a gate
 *   that is already open. The 0x1A6xxxxx block is writable from the M55-HP in this image: psram.c
 *   writes VBAT at 0x1A609000 and the pack's pinconf.c writes PINMUX at 0x1A603000, both on the
 *   path this firmware runs on the board.
 *
 * Unverified:
 *   That SERVICE_CLOCK_SET_ENABLE with CLKEN_HFOSCx2 lands on CGU->CLK_ENA[24] and on nothing
 *   else. The mapping is inferred from the two names; no source in the pack performs it and the SE
 *   firmware is not in the pack. And that a write to CGU->CLK_ENA from the M55-HP takes effect
 *   rather than being dropped by the SE's own access control: nothing in the pack writes that
 *   register.
 *
 * What this driver does about it, in order:
 *   1. Reads CGU->CLK_ENA first and checks bit 12 (ES0, "Enable RTSS_HP_CLK"). This code executes
 *      from RTSS_HP_CLK, so that bit has to read 1. If it does not, the window is not returning
 *      the real register and a read-modify-write would scatter nonsense across every clock gate in
 *      the system, so wh_pdm_init() refuses with WH_PDM_E_NOCLOCK instead.
 *   2. If bit 24 already reads 1, writes nothing. The smallest safe action, and the SVD reset
 *      value says it is the likely case.
 *   3. Only if bit 24 reads 0 does it write, preserving every other bit, and then read back.
 *   4. Publishes what it saw in wh_pdm_clock(), one word of WH_PDM_CLK_* flags, so a board record
 *      carries the evidence rather than a verdict.
 *   5. Returns WH_PDM_E_NOCLOCK, a code no other path produces, if any gate fails to read back,
 *      and never returns OK with the clock off. Silent zeros out of a PDM that is not clocking
 *      look exactly like a quiet room, which is the diagnosis this file exists to prevent.
 *
 * And wh_pdm_probe() closes the loop at run time: it releases the FIFO, watches PDM_FIFO_STAT, and
 * reports whether the fill level ever left zero. A register gate that reads back correctly while
 * no clock actually reaches the decimator is still caught there, with WH_PDM_E_DEAD.
 *
 * 3. What the bring-up step checks, in this order
 *
 *   1. wh_pdm_init() returned WH_PDM_OK, and wh_pdm_clock() has WH_PDM_CLK_76M8_ON,
 *      WH_PDM_CLK_PERIPH_ON and WH_PDM_CLK_SRC_76M8 set. Publish the whole word.
 *   2. wh_pdm_probe() returned WH_PDM_OK, and its wait_us is a few tens of microseconds rather
 *      than the timeout. If it returns WH_PDM_E_DEAD, the clock chain is the suspect and
 *      WH_PDM_CLK_76M8_WRITTEN in the same word says whether this driver had to write CGU at all.
 *   3. The probe's min_ch4 / max_ch4 differ. Equal means the decimator is clocking and the data
 *      line is stuck, which is a pad or a microphone, not a clock.
 *   4. Interrupts are enabled. app.c runs with PRIMASK set and wh_pdm_start() refuses with
 *      WH_PDM_E_MASKED rather than capturing nothing, but the caller has to unmask.
 *   5. After a second of capture, wh_pdm_samples() is near 16,000 and wh_pdm_overflows() is 0.
 *
 * 4. Narrowings, stated rather than assumed
 *
 * One producer: wh_audio_push() has one writer of wh_pcm_ring.head, and while capture is running
 * that writer is this ISR. Calling wh_audio_replay() at the same time corrupts the ring.
 *
 * The 2^32 carry: wh_pcm_ring.head and .tail are uint64_t on a 32-bit core, so the producer's
 * increment and the consumer's read are not atomic across a 32-bit boundary. Each field has one
 * writer, so the only exposure is the carry itself, once per 2^32 samples = 74.6 h of capture. It
 * is not handled here, because the ring's layout belongs to wh_audio.c.
 *
 * No DWT extension from the ISR. wh_time.h says wh_time_now() is not interrupt safe, because it
 * mutates one static wh_time_state. The ISR therefore reads DWT->CYCCNT raw and stores the low 32
 * bits, as wh_time_delay_us() does, and wh_pdm_idle_us() differences them in 32-bit arithmetic.
 * That is correct for any gap shorter than 2^32 cycles = 10.74 s and wraps silently beyond it, so
 * a watchdog polls wh_pdm_samples() as well. See wh_pdm_idle_us().
 */
#ifndef WH_PDM_H
#define WH_PDM_H

#include <stdint.h>

/* The two audio channels the on-board microphones land on (board_defs.h: PDM data/clock pair 2,
 * which the controller presents as channels 4 and 5). Named here rather than in the .c because a
 * caller that tunes a gain has to name a channel. */
#define WH_PDM_CH4  4u
#define WH_PDM_CH5  5u

/* Return codes. Distinct on purpose: the three ways this can fail want three different debugging
 * sessions and must never collapse into one.
  */
#define WH_PDM_OK           0
#define WH_PDM_E_ARG      (-1)   /* a null pointer or an out-of-range argument                  */
#define WH_PDM_E_STATE    (-2)   /* init/start/stop/probe called out of order                   */
#define WH_PDM_E_PINS     (-3)   /* pinconf_set() refused one of the two PDM pads               */
#define WH_PDM_E_NOCLOCK  (-4)   /* a clock gate did not read back. Section 2. NOT "no sound".  */
#define WH_PDM_E_DEAD     (-5)   /* gates look right, PDM_FIFO_STAT never left zero             */
#define WH_PDM_E_MASKED   (-6)   /* wh_pdm_start() with PRIMASK set: the ISR could never run    */

/* wh_pdm_clock(): what init could establish about the clock chain. Evidence, not a verdict; a
 * board record publishes the word and the reader draws the conclusion.
  */
#define WH_PDM_CLK_CGU_READABLE (1u << 0)  /* CGU->CLK_ENA read back with ES0 (bit 12) set, so
                                            * the window is returning the real register          */
#define WH_PDM_CLK_76M8_WAS_ON  (1u << 1)  /* CLK_ENA[24] already read 1; this driver wrote
                                            * nothing to CGU                                     */
#define WH_PDM_CLK_76M8_WRITTEN (1u << 2)  /* CLK_ENA[24] read 0 and this driver set it. If the
                                            * board later misbehaves in a way that smells of
                                            * clocks, this bit says we touched CGU               */
#define WH_PDM_CLK_76M8_ON      (1u << 3)  /* CLK_ENA[24] reads 1 after init                     */
#define WH_PDM_CLK_PERIPH_ON    (1u << 4)  /* EXPMST0_CTRL PDM_CKEN reads 1 after init           */
#define WH_PDM_CLK_SRC_76M8     (1u << 5)  /* EXPMST0_CTRL PDM_SEL reads 0, so the source is
                                            * 76M8_CLK and not the AUDIO_CLK pin                 */
#define WH_PDM_CLK_FORCE_ON     (1u << 6)  /* EXPMST0_CTRL IPCLK_FORCE and PCLK_FORCE both read
                                            * 1. psram_init() sets them in this image; observed
                                            * rather than set here                               */
#define WH_PDM_CLK_FIFO_MOVED   (1u << 7)  /* wh_pdm_probe() saw PDM_FIFO_STAT leave zero        */

/* The three gates init has to establish before it may return WH_PDM_OK. */
#define WH_PDM_CLK_REQUIRED (WH_PDM_CLK_76M8_ON | WH_PDM_CLK_PERIPH_ON | WH_PDM_CLK_SRC_76M8)

/* State. Monotonic apart from ready <-> running, which alternate. */
#define WH_PDM_STATE_DOWN     0u   /* wh_pdm_init() has not run, or it failed                    */
#define WH_PDM_STATE_READY    1u   /* clocks, pads and channels are up; the FIFO is held cleared */
#define WH_PDM_STATE_RUNNING  2u   /* the ISR is pushing into wh_pcm_ring                        */

/* Counters. All written by the ISR as single 32-bit stores, which are atomic on this core, so a
 * reader never sees half of one.
  */
typedef struct {
    uint32_t samples;      /* mono PCM samples wh_audio_push() ACCEPTED. Wraps after 2^32
                            * samples = 74.6 h of capture.                                       */
    uint32_t ring_drops;   /* samples wh_audio_push() refused because the PCM ring was full. Each
                            * one is audio that was captured and thrown away; the consumer is not
                            * keeping up. Distinct from `overflows`, which is the FIFO losing them
                            * before the CPU ever saw them.                                      */
    uint32_t overflows;    /* FIFO overflow interrupts serviced; reads 0 on a clean run.                    */
    uint32_t irqs;         /* warning interrupts serviced                                        */
    uint32_t drain_stalls; /* the handler hit its pass limit with PDM_FIFO_STAT still non-zero.
                            * Non-zero means the FIFO is filling faster than it drains, or the
                            * count is stuck; either way the next thing to look at.              */
    uint32_t peak_ch4;     /* max |sample| on channel 4 since wh_pdm_start(), 0..32768           */
    uint32_t peak_ch5;     /* the same for channel 5. Two mics on one data line: if one peak is
                            * moving and the other is not, that is a microphone, not a clock.    */
    uint32_t idle_us;      /* wh_pdm_idle_us() at the moment of the call                         */
    uint32_t clock;        /* wh_pdm_clock()                                                     */
    uint32_t state;        /* WH_PDM_STATE_*                                                     */
} wh_pdm_stats;

/* wh_pdm_probe() result. Enough to separate "no clock" from "clock but dead data line" from
 * "clock, live data line, quiet room", which are three different afternoons.
  */
typedef struct {
    uint32_t clock;     /* wh_pdm_clock() as of the probe, including WH_PDM_CLK_FIFO_MOVED       */
    uint32_t wait_us;   /* microseconds from releasing the FIFO to PDM_FIFO_STAT first reading
                         * non-zero. Expect a few tens; the first set needs the decimator to
                         * fill. 0 means it never did and the call returned WH_PDM_E_DEAD.       */
    uint32_t sets;      /* FIFO sets drained by the probe. 0 makes the four extremes meaningless */
    int32_t  min_ch4;   /* sample extremes over those sets. min == max says the decimator is
                         * clocking and the data line is stuck at one value, which is a pad or a
                         * microphone and not a clock.                                           */
    int32_t  max_ch4;
    int32_t  min_ch5;
    int32_t  max_ch5;
} wh_pdm_probe_result;

/* API */

/* Bring up the clocks (section 2), mux PDM_D2_B and PDM_C2_A, and program channels 4 and 5 for
 * 16 kHz. Leaves the FIFO held cleared and every PDM interrupt disabled at both the peripheral and
 * the NVIC, so nothing is captured until wh_pdm_start().
 *
 * Call after psram_init() in this image: psram_init() sets EXPMST0_CTRL IPCLK_FORCE and PCLK_FORCE,
 * and init records whether it found them set.
 *
 * Returns WH_PDM_OK, WH_PDM_E_NOCLOCK, WH_PDM_E_PINS or WH_PDM_E_STATE. */
int wh_pdm_init(void);

/* Release the FIFO and start pushing into wh_pcm_ring. Requires WH_PDM_STATE_READY and requires
 * interrupts to be enabled: app.c masks them and a start under PRIMASK would capture
 * exactly nothing, so this refuses with WH_PDM_E_MASKED instead. Resets every counter. */
int wh_pdm_start(void);

/* Stop capture: peripheral interrupts off, NVIC lines off, FIFO held cleared. The counters survive
 * so a run can be accounted for after the fact. Returns WH_PDM_OK from either state. */
int wh_pdm_stop(void);

/* Is the PDM actually clocking. Releases the FIFO with every interrupt still disabled, watches
 * PDM_FIFO_STAT for up to `timeout_us`, drains what arrived, and puts the FIFO back on hold.
 * Requires WH_PDM_STATE_READY, so it cannot fight the ISR.
 *
 * `timeout_us` 0 means the built-in default; values above 10,000,000 are clamped, because the
 * cycle arithmetic is 32-bit and 10.74 s is where it wraps.
 *
 * Returns WH_PDM_OK if the fill level left zero, WH_PDM_E_DEAD if it never did. */
int wh_pdm_probe(uint32_t timeout_us, wh_pdm_probe_result *out);

/* Copy the counters out. `out` may not be NULL. */
int wh_pdm_stats_get(wh_pdm_stats *out);

/* The two counters a watchdog reads, for callers that want one word rather than the struct. */
uint32_t wh_pdm_samples(void);
uint32_t wh_pdm_overflows(void);

/* Liveness. Microseconds since the ISR last accepted a sample, so a watchdog can tell "no samples
 * arriving" (this grows without bound) from "silence" (this stays near zero while peak_ch4 sits at
 * the noise floor).
 *
 * Returns WH_PDM_IDLE_MAX_US when capture has never produced a sample, and saturates there rather
 * than wrapping: the measurement is a 32-bit DWT difference and 2^32 cycles at 400 MHz is 10.74 s,
 * so a longer gap is indistinguishable from a short one. A watchdog that may sleep longer than
 * that compares wh_pdm_samples() between polls instead, which cannot alias for 74.6 h. */
uint32_t wh_pdm_idle_us(void);
#define WH_PDM_IDLE_MAX_US 10737418u   /* (2^32 - 1) / 400 cycles per us, floored */

/* The WH_PDM_CLK_* evidence word, and the state. Both valid at any time. */
uint32_t wh_pdm_clock(void);
uint32_t wh_pdm_state(void);

/* 5. Runtime tuning, because the alternative is a six-minute restage per experiment
 *
 * All three of these may be called while capture is running. The gain is one register store the
 * ISR never touches; the source is one word the ISR reads once per drain pass; the peak take masks
 * interrupts for four instructions. None of them stops or restarts the peripheral.
 *
 * The gain field is unsigned 8.4, so the code is a linear multiplier of code / 16:
 *
 *     0x001  0.0625x  (-24.1 dB)     0x010  1.0x  unity, the SVD's reset value
 *     0x00D  0.8125x  (-1.8 dB)      0x013  1.1875x  (+1.5 dB)   the pack's two demo values
 *     0x200  32.0x    (+30.1 dB)     0xFFF  255.94x  (+48.2 dB)  PDM_MAX_GAIN_CTRL
 *
 * From the SVD (AE822FA0E5597BS0_CM55_HP_View.svd, PDM_CH_GAIN gain[11:0], "Gain in unsigned 8.4
 * format", reset 0x10) and drivers/include/pdm.h (PDM_MAX_GAIN_CTRL 0xFFF, which Driver_PDM.c
 * refuses to exceed). What the pack does not say: whether the output saturates or wraps when the
 * product leaves int16, and whether a write mid-stream glitches. Both are unmeasured; the gain is
 * writable and LR_PEAK is published per record, so they can be checked on a board, and the
 * default keeps the microphone's measured level far from the rail.
 *
 * `ch` is 4 or 5; `code` is 1..PDM_MAX_GAIN_CTRL. Returns WH_PDM_OK, WH_PDM_E_ARG or
 * WH_PDM_E_STATE (the channels are not programmed until wh_pdm_init() has run). */
int wh_pdm_set_gain(uint32_t ch, uint32_t code);

/* The code currently programmed for `ch`, or 0 for a channel this driver does not own. Read back
 * out of this driver's own copy and not out of the register, so a caller that publishes it is
 * publishing what was asked for. */
uint32_t wh_pdm_gain(uint32_t ch);

/* Which microphone becomes the mono STREAM. Both channels are always read and both peaks are
 * always tracked, so this only decides what reaches wh_audio_push().
 *
 * The mean is not free: the two channels ship with different gains, so an average is dominated by
 * whichever is louder rather than being the 3 dB an average of uncorrelated noise would give. It
 * is only useful once the two are matched, which is what the runtime gain is for. */
#define WH_PDM_SRC_CH4   1u
#define WH_PDM_SRC_CH5   2u
#define WH_PDM_SRC_MEAN  3u
int wh_pdm_set_source(uint32_t src);
uint32_t wh_pdm_source(void);

/* The peak since the last call, and zero it. `p4` and `p5` may not be NULL.
 *
 * wh_pdm_stats.peak_ch4/5 keep meaning "since wh_pdm_start()" whatever this is called: every
 * sample passes through the span these two report, and a take folds the span into the session
 * figure before clearing it.
 *
 * Interrupts are masked across the read-and-clear, which is what makes it atomic against the
 * handler's own read-modify-write of the same words. Masking, not a lock: the handler cannot be
 * half way through a pass while this runs, because on this core the handler always runs to
 * completion before the thread resumes. PRIMASK is saved and restored rather than enabled
 * outright, so a caller that had interrupts masked still does afterwards. */
void wh_pdm_peak_take(uint32_t *p4, uint32_t *p5);

#endif /* WH_PDM_H */
