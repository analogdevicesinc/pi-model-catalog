/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * Sample-mode board_hal.h for the Alif Ensemble E8 M55-HP.
 *
 * Input comes from a buffer the host wrote over J-Link (see e8fw_mailbox.h),
 * output goes to a buffer in SRAM0 zone B, and the answer is one JSON line in
 * the mailbox. No peripheral is touched: there is no mic, camera or UART in
 * this mode. When the input runs out the run ends and the core parks.
 */
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <RTE_Components.h>
#include CMSIS_device_header

#include "board_hal.h"
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"
#include "e8fw_internal.h"

#ifndef E8FW_ENTRY
#define E8FW_ENTRY "unknown"
#endif
/* Samples of silence the hop reader puts before the input and the multiple of
 * the hop it pads the tail to (with at least E8FW_AUDIO_TAIL zeros). */
#ifndef E8FW_AUDIO_LEAD
#define E8FW_AUDIO_LEAD 0u
#endif
#ifndef E8FW_AUDIO_TAIL
#define E8FW_AUDIO_TAIL 0u
#endif
/* Output samples before the one aligned with input sample 0, reported to the
 * host in the mailbox (out_lead). The lead zeros delay the output by
 * E8FW_AUDIO_LEAD; an app whose synthesis adds its own delay (a streaming
 * overlap-add emits a hop late) sets the total here. */
#ifndef E8FW_OUT_LEAD
#define E8FW_OUT_LEAD E8FW_AUDIO_LEAD
#endif

/* ---- the mailbox ------------------------------------------------------- */

e8fw_mailbox_t e8fw_mailbox __attribute__((section(".e8_mailbox"), used, aligned(16)));
#define MB e8fw_mailbox

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;
extern uint8_t __e8_input_start[];
extern uint8_t __e8_input_end[];
extern uint8_t __e8_zone_b_start[];
extern uint8_t __e8_zone_b_end[];

/* ---- zone B layout: method pool | temp pool | cycle logs | output ------ */

/* Sized per image by build.py from the program itself:
 * method pool = memory-planned buffers + unplanned inputs + runtime structures,
 * temp pool = the largest Ethos-U scratch of any delegate. */
#if !defined(E8FW_METHOD_POOL) || !defined(E8FW_TEMP_POOL)
#error "E8FW_METHOD_POOL and E8FW_TEMP_POOL come from build.py"
#endif
/* 16 KiB of cycle logs (memmaps.CYCLE_LOG_BYTES): NPU cycles per Ethos-U job,
 * then CPU cycles per method execute. */
#define E8FW_CYCLE_LOG_CAP 3072u
#define E8FW_EXEC_LOG_CAP  1024u

void e8fw_pools(uint8_t **method, size_t *method_n, uint8_t **temp, size_t *temp_n) {
    *method = __e8_zone_b_start;
    *method_n = E8FW_METHOD_POOL;
    *temp = __e8_zone_b_start + E8FW_METHOD_POOL;
    *temp_n = E8FW_TEMP_POOL;
}

static uint32_t *cycle_log(void) {
    return (uint32_t *)(void *)(__e8_zone_b_start + E8FW_METHOD_POOL + E8FW_TEMP_POOL);
}

static uint32_t *exec_log(void) {
    return cycle_log() + E8FW_CYCLE_LOG_CAP;
}

static uint8_t *out_base(void) {
    return __e8_zone_b_start + E8FW_METHOD_POOL + E8FW_TEMP_POOL
           + (E8FW_CYCLE_LOG_CAP + E8FW_EXEC_LOG_CAP) * 4u;
}

/* ---- log ring ---------------------------------------------------------- */

void e8fw_log_write(const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        MB.log[MB.log_len % E8FW_LOG_CAP] = s[i];
        MB.log_len = MB.log_len + 1u;
    }
}

int board_uart_printf(const char *fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0) return n;
    if ((size_t)n >= sizeof buf) n = (int)sizeof buf - 1;
    e8fw_log_write(buf, (size_t)n);
    return n;
}

/* newlib's stdout and stderr (the Ethos-U driver logs through printf). */
int _write(int fd, const char *buf, int len) {
    (void)fd;
    if (len > 0) e8fw_log_write(buf, (size_t)len);
    return len;
}

/* ---- CPU cycle counter (DWT, extended past 32 bits) --------------------- */

static uint32_t cyc_last;
static uint64_t cyc_total;

static void cycles_start(void) {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    cyc_last = 0;
    cyc_total = 0;
}

uint64_t e8fw_cycles(void) {
    uint32_t now = DWT->CYCCNT;
    cyc_total += (uint32_t)(now - cyc_last);
    cyc_last = now;
    return cyc_total;
}

/* ---- NPU counters, fed by ethosu_glue.c -------------------------------- */

void e8fw_npu_record(uint32_t cycles, uint32_t npu_active, uint32_t mac_active) {
    uint32_t n = MB.npu_invocations;
    if (n < E8FW_CYCLE_LOG_CAP) {
        cycle_log()[n] = cycles;
        MB.cycles_log_n = n + 1u;
    }
    MB.npu_invocations = n + 1u;
    MB.npu_cycles_last = cycles;
    MB.npu_cycles_total = MB.npu_cycles_total + cycles;
    if (n == 0 || cycles < MB.npu_cycles_min) MB.npu_cycles_min = cycles;
    if (cycles > MB.npu_cycles_max) MB.npu_cycles_max = cycles;
    MB.npu_active_last = npu_active;
    MB.mac_active_last = mac_active;
    MB.npu_active_total = MB.npu_active_total + npu_active;
    MB.mac_active_total = MB.mac_active_total + mac_active;
    (void)e8fw_cycles();
}

/* ---- whole-call counters, fed by et_method_execute ------------------- */

void e8fw_exec_record(uint32_t cycles) {
    uint32_t n = MB.exec_calls;
    if (n < E8FW_EXEC_LOG_CAP) {
        exec_log()[n] = cycles;
        MB.exec_log_n = n + 1u;
    }
    MB.exec_calls = n + 1u;
    MB.exec_cycles_last = cycles;
    MB.exec_cycles_total = MB.exec_cycles_total + cycles;
    if (n == 0 || cycles < MB.exec_cycles_min) MB.exec_cycles_min = cycles;
    if (cycles > MB.exec_cycles_max) MB.exec_cycles_max = cycles;
}

/* ---- CRC-32 (IEEE, reflected), the same value as zlib.crc32 ----------- */

uint32_t e8fw_crc32(const uint8_t *p, uint32_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

/* ---- result line and end of run --------------------------------------- */

static char app_fields[E8FW_RESULT_CAP];
static uint8_t finished;

void e8fw_result_printf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(app_fields, sizeof app_fields, fmt, ap);
    va_end(ap);
}

static void park(void) __attribute__((noreturn));
static void park(void) {
    __DSB();
    for (;;) { __WFE(); }
}

/* newlib-nano's printf has no %llu. */
static const char *u64s(uint64_t v, char *buf) {
    char tmp[24];
    int n = 0;
    do { tmp[n++] = (char)('0' + (int)(v % 10u)); v /= 10u; } while (v && n < 23);
    for (int i = 0; i < n; i++) buf[i] = tmp[n - 1 - i];
    buf[n] = 0;
    return buf;
}

static void publish(uint32_t state, const char *status) {
    if (finished) park();
    finished = 1;
    MB.cpu_cycles_total = e8fw_cycles();
    SCB_CleanDCache();                       /* output buffer reaches SRAM */
    char tot[24], cpu[24], ext[24];
    snprintf((char *)MB.result, E8FW_RESULT_CAP,
             "{\"v\":2,\"entry\":\"%s\"%s%s,\"npu_calls\":%lu,\"npu_cycles\":%lu,"
             "\"npu_cycles_min\":%lu,\"npu_cycles_max\":%lu,\"npu_cycles_total\":%s,"
             "\"exec_calls\":%lu,\"exec_cycles_total\":%s,"
             "\"cpu_cycles\":%s,\"pte_crc\":\"0x%08lx\",\"status\":\"%s\"}",
             E8FW_ENTRY, app_fields[0] ? "," : "", app_fields,
             (unsigned long)MB.npu_invocations, (unsigned long)MB.npu_cycles_last,
             (unsigned long)MB.npu_cycles_min, (unsigned long)MB.npu_cycles_max,
             u64s(MB.npu_cycles_total, tot),
             (unsigned long)MB.exec_calls, u64s(MB.exec_cycles_total, ext),
             u64s(MB.cpu_cycles_total, cpu),
             (unsigned long)MB.pte_crc32, status);
    __DSB();
    MB.state = state;
    __DSB();
    park();
}

void e8fw_finish(void) {
    publish(E8FW_STATE_DONE, "ok");
    for (;;) {}
}

void e8fw_fail(uint32_t code, uint32_t detail, const char *msg) {
    if (msg) board_uart_printf("e8fw: error %lu (%lu): %s\r\n",
                               (unsigned long)code, (unsigned long)detail, msg);
    if (!MB.error) {
        MB.error = code;
        MB.et_error = detail;
    }
    publish(E8FW_STATE_ERROR, "error");
    for (;;) {}
}

/* newlib's exit path: app main() returned. */
void _exit(int status) {
    e8fw_fail(E8FW_ERR_APP_EXIT, (uint32_t)status, "app main returned");
}

/* ---- faults ------------------------------------------------------------ */

void e8fw_fault_c(uint32_t *frame) __attribute__((used, noreturn));
void e8fw_fault_c(uint32_t *frame) {
    MB.fault_pc = frame[6];
    e8fw_fail(E8FW_ERR_FAULT, SCB->CFSR, "fault");
}

__attribute__((naked)) static void fault_entry(void) {
    __asm volatile(
        "tst lr, #4\n"
        "ite eq\n"
        "mrseq r0, msp\n"
        "mrsne r0, psp\n"
        "b e8fw_fault_c\n");
}

void HardFault_Handler(void)        { fault_entry(); }
void MemManage_Handler(void)        { fault_entry(); }
void BusFault_Handler(void)         { fault_entry(); }
void UsageFault_Handler(void)       { fault_entry(); }
void SecureFault_Handler(void)      { fault_entry(); }

/* ---- board_init: validate the mailbox and bring the NPU up -------------- */

static const int16_t *in_pcm;
static uint32_t in_samples;      /* real samples in the input (interleaved values) */
#define IN_CH (MB.in_w ? MB.in_w : 1u)
static uint32_t in_pos;          /* virtual position, counting the lead */
static uint32_t windows_served;
static uint32_t out_samples;

void board_init(void) {
    MB.magic = E8FW_MAGIC;
    MB.version = E8FW_VERSION;
    MB.pte_addr = (uint32_t)(uintptr_t)model_pte;
    MB.pte_len = model_pte_len;
    MB.cycles_log_addr = (uint32_t)(uintptr_t)cycle_log();
    MB.cycles_log_cap = E8FW_CYCLE_LOG_CAP;
    MB.exec_log_addr = (uint32_t)(uintptr_t)exec_log();
    MB.exec_log_cap = E8FW_EXEC_LOG_CAP;
    MB.out_addr = (uint32_t)(uintptr_t)out_base();
    MB.out_cap = (uint32_t)(__e8_zone_b_end - out_base());
    MB.out_len = 0;
    MB.out_format = E8FW_OUT_NONE;
    MB.out_lead = E8FW_OUT_LEAD;
    if (MB.go != E8FW_GO) {
        MB.state = E8FW_STATE_WAIT;
        while (MB.go != E8FW_GO) { __NOP(); }
    }
    MB.state = E8FW_STATE_RUNNING;
    cycles_start();

    MB.pte_crc32 = e8fw_crc32(model_pte, model_pte_len);

    uintptr_t a = MB.in_addr, n = MB.in_len;
    if (n && (a < (uintptr_t)__e8_input_start || a + n > (uintptr_t)__e8_input_end || a + n < a))
        e8fw_fail(E8FW_ERR_INPUT, (uint32_t)a, "input outside zone A");

    int rc = e8fw_npu_init();
    if (rc) e8fw_fail(E8FW_ERR_NPU_INIT, (uint32_t)rc, "ethosu_init failed");
    board_uart_printf("e8fw: %s pte=%lu B crc=0x%08lx in=%lu B\r\n", E8FW_ENTRY,
                      (unsigned long)model_pte_len, (unsigned long)MB.pte_crc32,
                      (unsigned long)MB.in_len);
}

/* ---- audio ------------------------------------------------------------- */

/* Multichannel input is interleaved (in_w channels); every count below is in
 * interleaved values, and the lead/tail are E8FW_AUDIO_LEAD/TAIL frames. */
int board_audio_init(uint32_t sample_rate_hz, uint32_t channels) {
    uint32_t have = MB.in_w ? MB.in_w : 1u;
    if (MB.in_format != E8FW_IN_PCM16 || channels != have || MB.in_rate != sample_rate_hz)
        e8fw_fail(E8FW_ERR_INPUT, MB.in_rate, "input is not PCM16 with the app's rate and channel count");
    in_pcm = (const int16_t *)(uintptr_t)MB.in_addr;
    in_samples = MB.in_len / 2u;
    in_pos = 0;
    return 0;
}

uint32_t e8fw_input_remaining(void) {
    uint32_t total = E8FW_AUDIO_LEAD * IN_CH + in_samples;
    return in_pos >= total ? 0u : total - in_pos;
}

/* Sample at virtual position p: lead zeros, the input, then zeros. */
static inline float sample_at(uint32_t p) {
    if (p < E8FW_AUDIO_LEAD * IN_CH) return 0.0f;
    p -= E8FW_AUDIO_LEAD * IN_CH;
    return p < in_samples ? (float)in_pcm[p] * (1.0f / 32768.0f) : 0.0f;
}

/* A whole window per call. The first window is zero-padded when the input is
 * shorter than one window (python/demo.py pads the same way); later partial
 * windows are dropped, and an exhausted input ends the run. */
int board_audio_read(float *out, uint32_t samples) {
    if (in_pcm == NULL) board_audio_init(MB.in_rate, 1u);
    uint32_t left = e8fw_input_remaining();
    if (left == 0u || (left < samples && windows_served > 0u)) e8fw_finish();
    for (uint32_t i = 0; i < samples; i++) out[i] = sample_at(in_pos + i);
    in_pos += samples;
    windows_served++;
    return 0;
}

/* Hop reader: lead zeros, the input, then at least E8FW_AUDIO_TAIL zeros,
 * rounded up to a whole hop. Ends the run after the last hop. */
int board_read_audio_hop(float *out, uint32_t hop) {
    if (in_pcm == NULL) board_audio_init(MB.in_rate, 1u);
    uint32_t span = (E8FW_AUDIO_LEAD + E8FW_AUDIO_TAIL) * IN_CH + in_samples;
    uint32_t total = ((span + hop - 1u) / hop) * hop;
    if (in_pos >= total) e8fw_finish();
    for (uint32_t i = 0; i < hop; i++) out[i] = sample_at(in_pos + i);
    in_pos += hop;
    windows_served++;
    return 0;
}

int board_read_audio_frame(int16_t *out, uint32_t samples) {
    if (in_pcm == NULL) board_audio_init(MB.in_rate, 1u);
    uint32_t left = e8fw_input_remaining();
    if (left == 0u) e8fw_finish();
    for (uint32_t i = 0; i < samples; i++) {
        float v = sample_at(in_pos + i) * 32768.0f;
        out[i] = (int16_t)v;
    }
    in_pos += samples;
    windows_served++;
    return 0;
}

int board_write_audio_hop(const float *in, uint32_t hop) {
    int16_t *o = (int16_t *)(void *)out_base();
    uint32_t cap = MB.out_cap / 2u;
    if (out_samples + hop > cap) e8fw_fail(E8FW_ERR_INPUT, cap, "output buffer full");
    for (uint32_t i = 0; i < hop; i++) {
        float v = in[i] * 32768.0f;
        v = v > 32767.0f ? 32767.0f : (v < -32768.0f ? -32768.0f : v);
        o[out_samples + i] = (int16_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
    }
    out_samples += hop;
    MB.out_len = out_samples * 2u;
    MB.out_format = E8FW_OUT_PCM16;
    return 0;
}

/* ---- generic input / output ------------------------------------------ */

const void *e8fw_input(uint32_t *bytes, uint32_t *format, uint32_t *w, uint32_t *h) {
    if (bytes) *bytes = MB.in_len;
    if (format) *format = MB.in_format;
    if (w) *w = MB.in_w;
    if (h) *h = MB.in_h;
    return (const void *)(uintptr_t)MB.in_addr;
}

uint32_t e8fw_output_append(const void *data, uint32_t bytes, uint32_t format) {
    if (MB.out_format != E8FW_OUT_NONE && MB.out_format != format)
        e8fw_fail(E8FW_ERR_INPUT, format, "output format changed mid-run");
    if (MB.out_len + bytes > MB.out_cap || MB.out_len + bytes < MB.out_len)
        e8fw_fail(E8FW_ERR_INPUT, MB.out_cap, "output buffer full");
    memcpy(out_base() + MB.out_len, data, bytes);
    MB.out_len = MB.out_len + bytes;
    MB.out_format = format;
    return MB.out_len;
}

/* ---- float sensor streams (E8FW_IN_F32: in_h rows of in_w channels) ---- */

static uint32_t f32_pos;          /* next float to deliver, row-major */

static const float *f32_input(uint32_t min_channels, const char *what) {
    if (MB.in_format != E8FW_IN_F32 || MB.in_w < min_channels) {
        board_uart_printf("e8fw: %s needs float32 rows of at least %lu channel(s)\r\n",
                          what, (unsigned long)min_channels);
        e8fw_fail(E8FW_ERR_INPUT, MB.in_format, "input is not float32 rows with enough channels");
    }
    return (const float *)(uintptr_t)MB.in_addr;
}

static uint32_t f32_total(void) { return MB.in_len / 4u; }

/* One row's first n channels; the run ends after the last row. */
static void f32_row(float *const *dst, uint32_t n, const char *what) {
    const float *x = f32_input(n, what);
    uint32_t w = MB.in_w;
    if (f32_pos + w > f32_total()) e8fw_finish();
    for (uint32_t i = 0; i < n; i++) *dst[i] = x[f32_pos + i];
    f32_pos += w;
    windows_served++;
}

/* A window of n floats from the flattened stream. The first window is zero
 * padded when the input is shorter; later partial windows end the run. */
static int f32_window(float *out, uint32_t n, const char *what) {
    const float *x = f32_input(1u, what);
    uint32_t total = f32_total();
    if (f32_pos >= total || (total - f32_pos < n && windows_served > 0u)) e8fw_finish();
    for (uint32_t i = 0; i < n; i++) out[i] = f32_pos + i < total ? x[f32_pos + i] : 0.0f;
    f32_pos += n;
    windows_served++;
    return 0;
}

static int f32_init(const char *what) { (void)f32_input(1u, what); f32_pos = 0; return 0; }

int board_imu_init(uint32_t r) { (void)r; (void)f32_input(6u, "imu"); f32_pos = 0; return 0; }
int board_imu_read(float *ax, float *ay, float *az, float *gx, float *gy, float *gz) {
    float *d[6] = {ax, ay, az, gx, gy, gz};
    f32_row(d, 6u, "imu");
    return 0;
}
int board_accel_init(uint32_t r) { (void)r; (void)f32_input(3u, "accel"); f32_pos = 0; return 0; }
int board_accel_read(float *x, float *y, float *z) {
    float *d[3] = {x, y, z};
    f32_row(d, 3u, "accel");
    return 0;
}
int board_ecg_init(uint32_t r) { (void)r; return f32_init("ecg"); }
int board_ecg_read(float *o, uint32_t n) { return f32_window(o, n, "ecg"); }
int board_ppg_init(uint32_t r) { (void)r; return f32_init("ppg"); }
int board_ppg_read(float *o, uint32_t n) { return f32_window(o, n, "ppg"); }
int board_eeg_init(uint32_t r) { (void)r; return f32_init("eeg"); }
int board_eeg_read(float *o, uint32_t n) { return f32_window(o, n, "eeg"); }
int board_radar_init(uint32_t a, uint32_t b) { (void)a; (void)b; return f32_init("radar"); }
int board_radar_read(float *o, uint32_t n) { return f32_window(o, n, "radar"); }

/* ---- camera ------------------------------------------------------------ */

static uint32_t cam_w, cam_h, frames_served;

int board_camera_init(uint32_t w, uint32_t h) {
    if (MB.in_format != E8FW_IN_RGB888) e8fw_fail(E8FW_ERR_INPUT, MB.in_format, "input is not an RGB888 image");
    cam_w = w;
    cam_h = h;
    return 0;
}

/* The host image as one frame, only when it already has the app's size; an
 * app that takes other sizes resizes from e8fw_input() in its pre_post.c.
 * The second call ends the run. */
int board_camera_read_frame(void *f) {
    if (frames_served++) e8fw_finish();
    if (MB.in_w != cam_w || MB.in_h != cam_h)
        e8fw_fail(E8FW_ERR_INPUT, MB.in_w, "image size differs from the camera size; resize from e8fw_input()");
    memcpy(f, (const void *)(uintptr_t)MB.in_addr, (size_t)cam_w * cam_h * 3u);
    return 0;
}
