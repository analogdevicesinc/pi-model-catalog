/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * OSPI0 APS512XXN PSRAM bring-up on the DK-E8 (see e8fw_psram.h for JP7).
 *
 * The sequence, in order:
 *   0. take OSPI0 out of whatever state the board's own application left it in. A core
 *      reset does not reset the peripheral: an application that brought this PSRAM up leaves
 *      the controller in XIP mode, and with a transmit start threshold the DFP's
 *      ospi_send_polling() only ever raises (it ORs each transfer's into OSPI_TXFTLR), so a
 *      one-word command would wait in the FIFO for words that never come
 *      (those registers answer only with the OSPI0 peripheral clock on, and after power-up
 *      nothing has turned it on, so this function does before it touches them)
 *   1. force the OSPI0 clocks and switch the pad bank to 1.8 V
 *   2. mux the OSPI0 pins and pulse the device reset line
 *   3. run the DFP's XIP init, with an APS512 device init as its ram_init callback
 *   4. set the controller to the fixed-latency timing the device was programmed for
 *
 * Two settings are not in the DFP driver and the part needs both:
 *   - fixed read latency (mode register 0 = 0x24). Under the variable-latency
 *     default the first word of every 2 KB row reads back with a corrupted top
 *     byte, because the row-activation latency is not covered.
 *   - the XIP transfer opcodes. ospi_psram_xip_cfg() leaves them zero, which
 *     sends memory-mapped writes out as reads, so nothing is stored.
 */
#include <stdint.h>

#include <RTE_Components.h>
#include CMSIS_device_header
#include "pinconf.h"
#include "gpio.h"
#include "ospi.h"
#include "ospi_psram_xip.h"
#include "sys_ctrl_aes.h"

#include "e8fw_psram.h"

#define OSPI0_REG(o)       (*(volatile uint32_t *)(0x83000000u + (o)))
#define AES0_RXDS_DELAY    (*(volatile uint32_t *)0x83001020u)
#define OSPI0_CLK_CTRL     (*(volatile uint32_t *)0x4902F000u)
#define PAD_BANK_1V8       (*(volatile uint32_t *)0x1A609000u)

/* Mode-register write: command 0xC0, 32-bit register address, 16-bit data
 * (the byte in both DDR halves). Send only, octal DDR. */
static void mr_write(OSPI_Type *ospi, uint32_t addr, uint32_t val)
{
    static uint32_t buf[3];
    buf[0] = 0xC0u; buf[1] = addr; buf[2] = (val << 8) | val;
    ospi_transfer_t r;
    r.spi_frf = SPI_FRF_OCTAL; r.ddr = 1; r.inst_len = SPI_INST_L_8_BIT;
    r.addr_len = SPI_ADDR_L_32_BIT; r.dummy_cycle = 0;
    r.tx_total_cnt = 3; r.tx_current_cnt = 0; r.tx_buff = buf;
    ospi_send_polling(ospi, &r);
    for (volatile int d = 0; d < 20000; d++) { }
}

/* ram_init callback of ospi_psram_xip_init: reset the device, read its ID,
 * program its latency and transfer-mode registers, set the XIP opcodes. */
static int32_t aps512_init(OSPI_Type *ospi, AES_Type *aes)
{
    (void)aes;
    ospi_set_dfs(ospi, 16);

    /* global reset (command 0xFF, send only) */
    static uint32_t reset_cmd;
    reset_cmd = 0xFFu;
    ospi_transfer_t r;
    r.spi_frf = SPI_FRF_OCTAL; r.ddr = 1; r.inst_len = SPI_INST_L_8_BIT;
    r.addr_len = SPI_ADDR_L_0_BIT; r.dummy_cycle = 3; r.tx_total_cnt = 1; r.tx_current_cnt = 0;
    r.tx_buff = &reset_cmd;
    ospi_send_polling(ospi, &r);
    for (volatile int d = 0; d < 400000; d++) { }

    /* Mode register 2 identifies the part. Read with a fixed dummy count (no
     * read strobe), so a silent bus reads as zero; sweep the latency and OR the
     * results. Byte 0xDE is the APS512. */
    uint32_t id = 0;
    for (uint32_t wc = 2u; wc <= 12u; wc++) {
        ospi_disable(ospi);
        uint32_t v = ospi->OSPI_CTRLR0;
        v &= ~(SPI_CTRLR0_SPI_FRF_MASK | SPI_CTRLR0_TMOD_MASK | SPI_CTRLR0_SSTE_MASK);
        v |= (SPI_FRF_OCTAL << SPI_CTRLR0_SPI_FRF) | SPI_CTRLR0_TMOD_RECEIVE_ONLY;
        ospi->OSPI_CTRLR0 = v;
        ospi->OSPI_CTRLR1 = 0;
        ospi->OSPI_SPI_CTRLR0 = SPI_TRANS_TYPE_FRF_DEFINED
              | (1u << SPI_CTRLR0_SPI_DDR_EN_OFFSET)
              | (SPI_INST_L_8_BIT << SPI_CTRLR0_INST_L_OFFSET)
              | (SPI_ADDR_L_32_BIT << SPI_CTRLR0_ADDR_L_OFFSET)
              | (wc << SPI_CTRLR0_WAIT_CYCLES_OFFSET);
        ospi->OSPI_SER = 1u;
        ospi_enable(ospi);
        ospi->OSPI_DR[0] = 0x40u;   /* mode register read */
        ospi->OSPI_DR[0] = 0x02u;   /* register 2 */
        for (uint32_t to = 0; ospi_busy(ospi) && to < 500000u; to++) { }
        for (uint32_t to = 0; ospi->OSPI_RXFLR == 0u && to < 500000u; to++) { }
        if (ospi->OSPI_RXFLR) id |= ospi->OSPI_DR[0];
    }
    e8fw_stage.device_id = id;

    /* register 0: fixed read latency; 4: write latency; 8: single octal */
    mr_write(ospi, 0x0u, 0x24u);
    mr_write(ospi, 0x4u, 0x80u);
    mr_write(ospi, 0x8u, 0x01u);

    /* XIP transfer opcodes (the 8-bit command in both bytes) */
    ospi_disable(ospi);
    ospi->OSPI_XIP_INCR_INST       = (0x20u << 8) | 0x20u;   /* linear burst read  */
    ospi->OSPI_XIP_WRAP_INST       = (0x00u << 8) | 0x00u;   /* sync read          */
    ospi->OSPI_XIP_WRITE_INCR_INST = (0xA0u << 8) | 0xA0u;   /* linear burst write */
    ospi->OSPI_XIP_WRITE_WRAP_INST = (0x80u << 8) | 0x80u;   /* sync write         */
    ospi->OSPI_XIP_CNT_TIME_OUT    = 255u;
    ospi_enable(ospi);
    return 0;
}

/* OSPI0 pins as the DK-E8 wires them: D0-D7 on P2_0..P2_7, RXDS on P1_6,
 * SCLK/SCLKN on P3_0/P3_1, chip select on P3_2. Fast slew and 12 mA drive for
 * clean 100 MHz DDR edges; data and strobe pads read-enabled. */
static int setup_pins(void)
{
    PAD_BANK_1V8 |= 1u;
    const uint8_t in  = PADCTRL_READ_ENABLE | PADCTRL_SLEW_RATE_FAST | PADCTRL_OUTPUT_DRIVE_STRENGTH_12MA;
    const uint8_t out = PADCTRL_SLEW_RATE_FAST | PADCTRL_OUTPUT_DRIVE_STRENGTH_12MA;
    const uint8_t af1 = PINMUX_ALTERNATE_FUNCTION_1;
    int r = 0;
    for (uint8_t pin = PIN_0; pin <= PIN_7; pin++) r |= pinconf_set(PORT_2, pin, af1, in);
    r |= pinconf_set(PORT_1, PIN_6, af1, in);    /* RXDS  */
    r |= pinconf_set(PORT_3, PIN_0, af1, out);   /* SCLK  */
    r |= pinconf_set(PORT_3, PIN_1, af1, out);   /* SCLKN */
    r |= pinconf_set(PORT_3, PIN_2, af1, out);   /* CS    */
    return r;
}

/* Pulse the device reset line (active low). The net is on LPGPIO P15_1, P15_2
 * or P15_6 depending on the board revision, so all three are driven. */
static void reset_pulse(void)
{
    const uint8_t pad = PADCTRL_READ_ENABLE | PADCTRL_OUTPUT_DRIVE_STRENGTH_12MA;
    const uint8_t pins[3] = {1, 2, 6};
    for (int i = 0; i < 3; i++) {
        pinconf_set(PORT_15, pins[i], PINMUX_ALTERNATE_FUNCTION_0, pad);
        gpio_set_software_mode(LPGPIO, pins[i]);
        gpio_set_direction_output(LPGPIO, pins[i]);
        gpio_set_value_high(LPGPIO, pins[i]);
    }
    for (volatile int d = 0; d < 200000; d++) { }
    for (int i = 0; i < 3; i++) gpio_set_value_low(LPGPIO, pins[i]);
    for (volatile int d = 0; d < 2000000; d++) { }
    for (int i = 0; i < 3; i++) gpio_set_value_high(LPGPIO, pins[i]);
    for (volatile int d = 0; d < 4000000; d++) { }
}

int e8fw_psram_init(void)
{
    OSPI_Type *ospi = (OSPI_Type *)OSPI0_BASE;
    AES_Type *aes = (AES_Type *)AES0_BASE;

    CLKCTL_PER_SLV->OSPI_CTRL |= 1u;             /* the OSPI0 peripheral clock, off after power-up */
    __DSB();
    OSPI0_CLK_CTRL |= (1u << 31) | (1u << 30);   /* force the OSPI0 IP and PCLK clocks */
    __DSB();
    aes_disable_xip(aes);
    ospi_disable(ospi);                          /* also empties both FIFOs */
    ospi->OSPI_DMACR = 0u;
    ospi->OSPI_SER = 0u;
    ospi->OSPI_TXFTLR = 0u;
    ospi->OSPI_RXFTLR = 0u;
    __DSB();
    if (setup_pins()) return -1;
    reset_pulse();

    ospi_psram_xip_config cfg = {0};
    cfg.instance = OSPI_INSTANCE_0;
    cfg.ram_init = aps512_init;
    cfg.ram_type = RAM_TYPE_PSRAM;
    if (ospi_psram_xip_init(&cfg) < 0) return -2;

    /* Fixed-latency timing: XIP read wait cycles 3 (XIP_CTRL[17:13]), XIP write
     * wait cycles 3 (XIP_WRITE_CTRL[20:16]), read-strobe delay 6 (AES0). */
    OSPI0_REG(0x08) = 0u;
    OSPI0_REG(0x108) = (OSPI0_REG(0x108) & ~(0x1Fu << 13)) | (3u << 13);
    OSPI0_REG(0x148) = (OSPI0_REG(0x148) & ~(0x1Fu << 16)) | (3u << 16);
    AES0_RXDS_DELAY = 6u | (6u << 8);
    OSPI0_REG(0x08) = 1u;
    __DSB();
    return 0;
}
