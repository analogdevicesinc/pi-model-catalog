/* Copyright © 2026 Analog Devices, Inc. */
/* The work either side of the forward pass, for a caller writing its own loop.
 *
 * Where the tokenizer is. Text never reaches the device. The prompt is encoded
 * to token ids on the host against weights/tokenizer.json, a 25,353-entry
 * ByteLevel BPE, and the device receives ids and returns ids. So there is no
 * tokenizer here to call: the preprocessing that remains on device is the one
 * check below, that a prompt leaves room in the context window to generate into.
 *
 * What postprocessing is. One token id out of a row of logits. The model's own
 * output head produces the logits and `sample.h` holds the selection and the
 * sampler; this is the two of them in one call, which is the shape a caller with
 * a dense logit row needs and the shape it would otherwise write itself.
 *
 * How this relates to app.c. The bundled application does not call these. It
 * drives `head.h`, whose Ethos-U85 engine never materialises a dense logit row:
 * it refines only the rows the sampler will read and hands back a candidate list
 * already sorted. That path is the faster one and it is the one the entry's
 * published figures were measured on. These two functions are the plain path,
 * for the Cortex-M55 head, which does produce every logit, and for an integrator
 * who wants the arithmetic without the engine-selection machinery around it.
 */
#ifndef SLM_PRE_POST_H
#define SLM_PRE_POST_H

#include <stdint.h>

#include "sample.h"

/* Preprocessing: does an encoded prompt leave room to generate?
 *
 * `seq_len` is the model's context window, which the model.bin header states and
 * which sizes the KV cache, so it is read from the model rather than assumed
 * here. Returns the number of tokens that could still be generated, which is 0
 * when the prompt fills or overruns the window, and 0 for a prompt of no tokens,
 * because a generation with no context to continue is not a request this model
 * answers. A caller that wants a longer run than this allows has to re-prefill a
 * trailing slice of its own output as the next prompt; nothing on the device
 * does that for it.
 */
int slm_pre_room_to_generate(int n_prompt, int seq_len);

/* Postprocessing: one token id out of `n` dense logits.
 *
 * Selects the top SLM_NCAND by value and samples one, which is greedy when
 * `p->temperature` is zero. `top1` and `gap` receive the leading logit and its
 * margin over the runner-up, the pair the device reports per token so a caller
 * can see how decided a choice was; either may be NULL. `rng` is unused on a
 * greedy request and must be non-NULL otherwise.
 *
 * Returns the token id, or -1 when `n` is not positive.
 */
int32_t slm_post_token_from_logits(const float *logits, int n,
                                   const slm_sample_params *p, slm_rng *rng,
                                   float *top1, float *gap);

#endif /* SLM_PRE_POST_H */
