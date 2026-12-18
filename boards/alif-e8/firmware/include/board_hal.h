/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
#ifndef BOARD_HAL_H
#define BOARD_HAL_H

#include <stdint.h>

/*
 * The board interface every catalog entry's arm/app.c calls.
 *
 * What ships here is the DK-E8 sample-mode implementation in
 * firmware/hal/board_hal_e8.c: every input function below reads the buffer the
 * host wrote over J-Link (see e8fw_mailbox.h), and the output goes back the
 * same way. It drives no microphone, camera, IMU or other live peripheral. A
 * product implements these same functions over Alif's peripheral drivers.
 */

void board_init(void);

/* Log text: the mailbox log ring in the DK-E8 image. */
int  board_uart_printf(const char *fmt, ...);

/* Audio, 16-bit PCM from the host buffer (the rate and channel count the app
 * asks for must match the input's). */
int  board_audio_init(uint32_t sample_rate_hz, uint32_t channels);
int  board_audio_read(float *out, uint32_t samples);
int  board_read_audio_frame(int16_t *out, uint32_t samples);
int  board_read_audio_hop(float *out, uint32_t hop);
int  board_write_audio_hop(const float *in, uint32_t hop);

/* Image: the host's RGB888 picture as one frame. */
int  board_camera_init(uint32_t w, uint32_t h);
int  board_camera_read_frame(void *rgb_frame);

/* Sensor streams: float32 rows from the host buffer. IMU rows carry six
 * channels (ax, ay, az, gx, gy, gz), accelerometer rows three; the other
 * streams read windows of the flattened rows. */
int  board_imu_init(uint32_t sample_rate_hz);
int  board_imu_read(float *ax, float *ay, float *az, float *gx, float *gy, float *gz);
int  board_accel_init(uint32_t sample_rate_hz);
int  board_accel_read(float *x, float *y, float *z);
int  board_ecg_init(uint32_t sample_rate_hz);
int  board_ecg_read(float *out, uint32_t samples);
int  board_ppg_init(uint32_t sample_rate_hz);
int  board_ppg_read(float *out, uint32_t samples);
int  board_eeg_init(uint32_t sample_rate_hz);
int  board_eeg_read(float *out, uint32_t samples);
int  board_radar_init(uint32_t range_bins, uint32_t doppler_bins);
int  board_radar_read(float *range_doppler, uint32_t n);

#endif
