/* This file is derived from Device/core/rtss_hp/linker/linker_gnu_tcm.ld.src in the Alif
 * Semiconductor Ensemble pack 2.1.0 and is under the terms of the two notices below
 * (boards/alif-e8/LICENSE-ALIF-SLA.txt holds the agreement), not under the Apache
 * License 2.0 that covers the rest of this directory.
 *
 * Copyright (c) 2026 Analog Devices, Inc.
 * Modified from the pack's file by the copyright holder above: the MEMORY regions moved
 * to the generated e8fw_memory.ld and the section layout rewritten for the DK-E8
 * sample-mode images (mailbox, program, bulk buffers, input and ExecuTorch pools); see
 * boards/alif-e8/NOTICE. */

/* This file was ported to work on Alif Semiconductor Ensemble family of devices. */

/* Copyright (C) 2023 Alif Semiconductor - All Rights Reserved.
 * Use, distribution and modification of this code is permitted under the
 * terms stated in the Alif Semiconductor Software License Agreement
 *
 * You should have received a copy of the Alif Semiconductor Software
 * License Agreement with this file. If not, please write to:
 * contact@alifsemi.com, or visit: https://alifsemi.com/license
 *
 */

/*
 * Copyright (c) 2021 Arm Limited. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
/*
 * Sample-mode firmware layout for the Alif Ensemble E8 M55-HP, loaded over
 * J-Link into TCM and SRAM (nothing goes to MRAM).
 *
 * The MEMORY block comes from e8fw_memory.ld, which build.py writes per
 * image from memmaps.py: memory map "zoneAB" (two SRAM0
 * windows no other bus master writes on a board whose boot image keeps the
 * M55-HE running and SRAM1 off) or "full8" (all 8 MiB of SRAM0 + SRAM1).
 * See README.md, "Memory layouts".
 *
 *   ITCM     vectors, code
 *   DTCM     mailbox (4 KiB, fixed at 0x20000000), rodata, data, bss, heap, stack
 *   SRAM0_A  the .pte (loaded with the image), the app's .e8_bulk buffers
 *            (NOLOAD, zeroed at boot), then the host-written input
 *   SRAM0_B  ExecuTorch method pool, temp pool (NPU scratch), cycle log, output
 */

INCLUDE e8fw_memory.ld

E8FW_HEAP_SIZE  = DEFINED(E8FW_HEAP_SIZE)  ? E8FW_HEAP_SIZE  : 0x00010000;
E8FW_STACK_SIZE = DEFINED(E8FW_STACK_SIZE) ? E8FW_STACK_SIZE : 0x00020000;

ENTRY(Reset_Handler)

SECTIONS
{
  /DISCARD/ :
  {
    *(.ARM.extab* .gnu.linkonce.armextab.*)
  }

  .vectors 0x00000000 :
  {
    KEEP(*(.vectors))
  } > ITCM

  .text : ALIGN(8)
  {
    *(.text*)
    KEEP(*(.init))
    KEEP(*(.fini))
    *(.glue_7) *(.glue_7t) *(.vfp11_veneer) *(.v4_bx)
  } > ITCM

  /* Fixed host contract: the mailbox is the first 4 KiB of DTCM. */
  .e8_mailbox 0x20000000 (NOLOAD) :
  {
    KEEP(*(.e8_mailbox))
    . = 0x1000;
  } > DTCM

  /* rodata and data are loaded in place by the host (VMA == LMA), so there is
   * no copy table. */
  .rodata : ALIGN(8)
  {
    *(EXCLUDE_FILE(*.bulk.o) .rodata*)
    . = ALIGN(4);
    PROVIDE_HIDDEN(__preinit_array_start = .);
    KEEP(*(.preinit_array))
    PROVIDE_HIDDEN(__preinit_array_end = .);
    . = ALIGN(4);
    PROVIDE_HIDDEN(__init_array_start = .);
    KEEP(*(SORT(.init_array.*)))
    KEEP(*(.init_array))
    PROVIDE_HIDDEN(__init_array_end = .);
    . = ALIGN(4);
    PROVIDE_HIDDEN(__fini_array_start = .);
    KEEP(*(SORT(.fini_array.*)))
    KEEP(*(.fini_array))
    PROVIDE_HIDDEN(__fini_array_end = .);
    KEEP(*(.eh_frame*))
  } > DTCM

  .ARM.exidx : ALIGN(4)
  {
    __exidx_start = .;
    *(.ARM.exidx* .gnu.linkonce.armexidx.*)
    __exidx_end = .;
  } > DTCM

  .data : ALIGN(8)
  {
    *(vtable)
    *(.data*)
    *(.got*)
    . = ALIGN(8);
  } > DTCM

  .tdata : ALIGN(8)
  {
    __tls_base = .;
    __arm32_tls_tcb_offset = .;
    *(.tdata .tdata.* .gnu.linkonce.td.*)
    __tdata_end = .;
  } > DTCM

  .tbss (NOLOAD) : ALIGN(8)
  {
    *(.tbss .tbss.* .gnu.linkonce.tb.*)
    *(.tcommon)
    __tbss_end = .;
  } > DTCM

  .copy.table : ALIGN(4)
  {
    __copy_table_start__ = .;
    __copy_table_end__ = .;
  } > DTCM

  .zero.table : ALIGN(4)
  {
    __zero_table_start__ = .;
    LONG(ADDR(.bss))
    LONG(SIZEOF(.bss) / 4)
    LONG(ADDR(.e8_bulk))
    LONG(SIZEOF(.e8_bulk) / 4)
    __zero_table_end__ = .;
  } > DTCM

  .bss (NOLOAD) : ALIGN(8)
  {
    __bss_start__ = .;
    *(EXCLUDE_FILE(*.bulk.o) .bss)
    *(EXCLUDE_FILE(*.bulk.o) .bss.*)
    *(EXCLUDE_FILE(*.bulk.o) COMMON)
    . = ALIGN(8);
    __bss_end__ = .;
  } > DTCM

  .heap (NOLOAD) : ALIGN(8)
  {
    __end__ = .;
    PROVIDE(end = .);
    . = . + E8FW_HEAP_SIZE;
    . = ALIGN(8);
    __HeapLimit = .;
  } > DTCM

  .stack (ORIGIN(DTCM) + LENGTH(DTCM) - E8FW_STACK_SIZE) (NOLOAD) : ALIGN(8)
  {
    __StackLimit = .;
    . = . + E8FW_STACK_SIZE;
    . = ALIGN(8);
    __StackTop = .;
  } > DTCM
  PROVIDE(__stack = __StackTop);
  ASSERT(__StackLimit >= __HeapLimit, "DTCM overflowed: rodata + data + bss + heap + stack exceed 1 MiB")

  /* Zone A: the program, loaded with the image, then the app's large buffers
   * (never loaded, zeroed at boot), then the input the host writes. */
  .model_pte : ALIGN(16)
  {
    KEEP(*(.model_pte))
    . = ALIGN(64);
  } > SRAM0_A
  /* Read-only data of the sources the sidecar lists in bulk_sources (their
   * objects are named *.bulk.o), loaded with the image. */
  .e8_bulk_ro : ALIGN(16)
  {
    *.bulk.o(.rodata .rodata.*)
    . = ALIGN(64);
  } > SRAM0_A
  .e8_bulk (NOLOAD) : ALIGN(64)
  {
    __e8_bulk_start = .;
    *(.e8_bulk .e8_bulk.*)
    *.bulk.o(.bss .bss.* COMMON)
    . = ALIGN(64);
    __e8_bulk_end = .;
  } > SRAM0_A
  __e8_input_start = .;
  __e8_input_end = ORIGIN(SRAM0_A) + LENGTH(SRAM0_A);

  /* Zone B: never loaded; the runtime carves its pools from here. */
  __e8_zone_b_start = ORIGIN(SRAM0_B);
  __e8_zone_b_end = ORIGIN(SRAM0_B) + LENGTH(SRAM0_B);

  PROVIDE(__stack_limit = __StackLimit);
  __tdata_size = __tdata_end - __tls_base;
  __tbss_size = __tbss_end - __tdata_end;
  __tls_end = __tbss_end;
}
