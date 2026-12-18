#ifndef SPEECH_INTENT_MICRO_PRE_POST_H
#define SPEECH_INTENT_MICRO_PRE_POST_H

#include <stdint.h>

#define INTENT_N_MFCC      13
#define INTENT_N_FRAMES    50
#define INTENT_N_ACTIONS    4
#define INTENT_N_OBJECTS    5
#define INTENT_N_LOCATIONS  4

/* MFCC front-end parameters. Standardised on the shared audio_pipelines DSP
 * library (power-of-two n_fft, no centering, Slaney mel) so the firmware
 * feature is the same definition the Python demo / export use.
 *   sr=16000, n_fft=512, hop=512, n_mels=40, n_mfcc=13, fmin=0, fmax=8000.
 * MFCC = orthonormal DCT-II of the natural-log Slaney mel spectrogram.
 * A fixed-length analysis window of INTENT_MFCC_WINDOW samples yields exactly
 * INTENT_N_FRAMES frames: n_fft + (N_FRAMES-1)*hop. */
#define INTENT_SR          16000
#define INTENT_N_FFT       512
#define INTENT_HOP         512
#define INTENT_N_MELS      40
#define INTENT_N_FREQ      (INTENT_N_FFT / 2 + 1)   /* 257 */
#define INTENT_LOG_EPS     1e-10f
#define INTENT_MFCC_WINDOW (INTENT_N_FFT + (INTENT_N_FRAMES - 1) * INTENT_HOP)

/* Speech-presence gate. The model is a closed-set classifier with no "nothing
 * was said" output, so every window it is given yields a triple, and on audio
 * holding no command it can yield one at probability 1.0. The gate in front of
 * it asks what the heads cannot: does this window carry the 2 to 12 Hz
 * amplitude modulation that running speech has, and a steady sound does not.
 * Same constants and same arithmetic as python/speech_gate.py, so the firmware
 * and the laptop demo accept and reject the same windows.
 *   envelope   e[b] = mean of x^2 over INTENT_GATE_BLOCK samples
 *   floor      e[b] <- max(e[b], INTENT_GATE_FLOOR_REL * max_b e[b])
 *   score      sqrt of the DFT band power of 0.5*ln(e), Hann-windowed and
 *              mean-subtracted, over bins INTENT_GATE_BIN_LO..INTENT_GATE_BIN_HI
 * Bin spacing is 125/200 = 0.625 Hz, so bins 4..19 are 2.500 to 11.875 Hz. The
 * floor is relative to the window's own loudest block and the envelope is
 * mean-subtracted, so the score does not move with recording level. */
#define INTENT_GATE_BLOCK     128
#define INTENT_GATE_N_BLOCKS  (INTENT_MFCC_WINDOW / INTENT_GATE_BLOCK)   /* 200 */
#define INTENT_GATE_FLOOR_REL 1e-8f
#define INTENT_GATE_BIN_LO    4
#define INTENT_GATE_BIN_HI    19
/* Fitted on 600 commands composed from Speech Commands v2 validation-list
 * talkers, which are disjoint from both the training files and the list the
 * entry's accuracies are reported on, against 600 windows of public-domain or
 * CC BY music and 600 public-domain or CC BY noise recordings levelled like a
 * command: the value maximising accepted commands minus accepted non-speech,
 * taking the midpoint where that is flat. Must equal THRESHOLD in
 * python/speech_gate.py, or the board and the laptop demo run the model on
 * different windows. */
#define INTENT_GATE_THRESHOLD 2.8704f

typedef struct {
    uint8_t action;
    uint8_t object;
    uint8_t location;
    float action_conf;
    float object_conf;
    float location_conf;
} intent_result_t;

extern const char *const intent_action_names[INTENT_N_ACTIONS];
extern const char *const intent_object_names[INTENT_N_OBJECTS];
extern const char *const intent_location_names[INTENT_N_LOCATIONS];

/* Compute MFCCs for a mono 16 kHz window and write them in the model's
 * (INTENT_N_MFCC, INTENT_N_FRAMES) row-major layout into mfcc_out (which must
 * hold INTENT_N_MFCC * INTENT_N_FRAMES floats). The window is cropped /
 * zero-padded to INTENT_MFCC_WINDOW samples so exactly INTENT_N_FRAMES frames
 * are produced. */
void intent_compute_mfcc(const float *audio, uint32_t n_samples, float *mfcc_out);

/* Modulation score for a mono 16 kHz window: the energy in the 2.5 to 11.9 Hz
 * band of its log RMS envelope. The window is cropped / zero-padded to
 * INTENT_MFCC_WINDOW samples, the same window intent_compute_mfcc reads. */
float intent_speech_modulation(const float *audio, uint32_t n_samples);

/* Non-zero when the window carries syllable-rate modulation, so it is worth
 * classifying. Zero means "no command detected" and the model is not run. */
int intent_speech_present(const float *audio, uint32_t n_samples);

/* Capture one window of audio: microphone samples on a board with a
 * microphone, the clip the host wrote in the DK-E8 image. Returns 0 on
 * success. */
int intent_capture_window(float *window_out);

/* Capture audio and extract MFCCs, without the gate. */
void intent_capture_and_extract_mfcc(float *mfcc_out);
void intent_postprocess(const float *action_logits,
                        const float *object_logits,
                        const float *location_logits,
                        intent_result_t *out);

#endif
