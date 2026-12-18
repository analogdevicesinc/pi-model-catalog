/* The PDM microphone interface for an image without a microphone path.
 *
 * Live mode's loop calls these whether its source is the DevKit's microphones or a recording
 * (WH_BOOT_LIVE_BLOB). This image transcribes recordings only, so capture refuses to start and
 * every reading is zero: the record fields that carry the microphones' gains and peaks read 0. */
#include "wh_pdm.h"

int      wh_pdm_init(void)                                    { return WH_PDM_E_STATE; }
int      wh_pdm_start(void)                                   { return WH_PDM_E_STATE; }
int      wh_pdm_stop(void)                                    { return WH_PDM_OK; }
int      wh_pdm_probe(uint32_t timeout_us, wh_pdm_probe_result *out)
{
    (void)timeout_us;
    (void)out;
    return WH_PDM_E_STATE;
}
uint32_t wh_pdm_samples(void)                                 { return 0u; }
int      wh_pdm_set_gain(uint32_t ch, uint32_t code)          { (void)ch; (void)code; return WH_PDM_OK; }
uint32_t wh_pdm_gain(uint32_t ch)                             { (void)ch; return 0u; }
int      wh_pdm_set_source(uint32_t src)                      { (void)src; return WH_PDM_OK; }
uint32_t wh_pdm_source(void)                                  { return 0u; }
void     wh_pdm_peak_take(uint32_t *p4, uint32_t *p5)         { if (p4) *p4 = 0u; if (p5) *p5 = 0u; }
