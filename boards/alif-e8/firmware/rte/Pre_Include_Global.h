/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/* Included before every source file of the image (-include). */
#ifndef PRE_INCLUDE_GLOBAL_H
#define PRE_INCLUDE_GLOBAL_H

/* build.py passes -DETHOSU_ARCH=u55 for an Ethos-U55 image */
#ifndef ETHOSU_ARCH
#define ETHOSU_ARCH u85
#endif

#endif /* PRE_INCLUDE_GLOBAL_H */
