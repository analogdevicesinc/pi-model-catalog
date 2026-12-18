/* Copyright © 2026 Analog Devices, Inc. */
/* Polynomial expf and erff used in place of libm by the forward pass and the sampler.
 * slm_expf_vec is Helium on the device and a loop over slm_expf elsewhere; the two agree bit for
 * bit. */
#ifndef SLM_FASTMATH_H
#define SLM_FASTMATH_H

float slm_expf(float x);
float slm_erff(float x);
void  slm_expf_vec(const float *x, float *y, int n);

#endif
