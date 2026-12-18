/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * Reset handler for sample-mode images. Replaces the DFP's startup.c.
 *
 * The host starts this image on a core the board's own boot image was running
 * a moment ago (an RTOS app with interrupts, SysTick, a process stack and a
 * warm data cache). Before SystemInit runs, put the core back in a clean state:
 *   - main stack, MSPLIM/PSPLIM, CONTROL = 0 (privileged, MSP)
 *   - PRIMASK set, BASEPRI 0, SysTick off, every NVIC line disabled and unpended
 *   - data cache disabled and invalidated WITHOUT cleaning: dirty lines left by
 *     the previous app would otherwise be written back over the program and the
 *     input the host has just put in SRAM
 * SystemInit then sets VTOR, the MPU and the caches as the DFP intends.
 * This image polls the NPU, so interrupts stay masked for the whole run;
 * faults still reach their handlers.
 */
#include <stdint.h>

#include <RTE_Components.h>
#include CMSIS_device_header

extern uint32_t __StackTop;
extern uint32_t __StackLimit;
extern void SystemInit(void);

__attribute__((used, noreturn)) void e8fw_reset_c(void);

__attribute__((naked, noreturn)) void Reset_Handler(void) {
    __asm volatile(
        "cpsid i\n"
        "movs r0, #0\n"
        "msr  msplim, r0\n"
        "msr  psplim, r0\n"
        "msr  basepri, r0\n"
        "msr  control, r0\n"
        "isb\n"
        "ldr  r1, =__StackTop\n"
        "msr  msp, r1\n"
        "ldr  r0, =__StackLimit\n"
        "msr  msplim, r0\n"
        "b    e8fw_reset_c\n");
}

void e8fw_reset_c(void) {
    SysTick->CTRL = 0;
    for (uint32_t i = 0; i < sizeof(NVIC->ICER) / sizeof(NVIC->ICER[0]); i++) {
        NVIC->ICER[i] = 0xFFFFFFFFu;
        NVIC->ICPR[i] = 0xFFFFFFFFu;
    }
    SCB->ICSR = SCB_ICSR_PENDSTCLR_Msk | SCB_ICSR_PENDSVCLR_Msk;
    __DSB();
    __ISB();

    /* Data cache off, then invalidate by set/way (no clean). */
    SCB->CCR &= ~(uint32_t)SCB_CCR_DC_Msk;
    __DSB();
    __ISB();
    SCB_InvalidateDCache();
    SCB_InvalidateICache();

    SystemInit();
    __PROGRAM_START();
}
