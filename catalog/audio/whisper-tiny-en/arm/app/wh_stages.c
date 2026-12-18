/* Weak stubs for the three pipeline stages and for live mode. app/wh_stages.h has the mechanism.
 *
 * Each returns an unimplemented code and touches nothing. A stage defines the same symbol strongly
 * in its own translation unit and the linker drops the stub. */
#include "wh_stages.h"
#include "wh_engine.h"

__attribute__((weak)) int wh_stage_frontend(wh_stage_ctx *ctx)
{
    (void)ctx;
    return WH_STAGE_UNIMPL;   /* pre_post.c defines it strongly */
}

__attribute__((weak)) int wh_stage_encoder(wh_stage_ctx *ctx)
{
    (void)ctx;
    return WH_STAGE_UNIMPL;   /* app/wh_encoder.c defines it strongly */
}

__attribute__((weak)) int wh_stage_decoder(wh_stage_ctx *ctx)
{
    (void)ctx;
    return WH_STAGE_UNIMPL;   /* app/wh_decoder.c defines it strongly */
}

/* LIVE mode. app/wh_live.c defines both of these strongly. An image built without it (a
 * WH_CFG_SELFTEST build) links these stubs, which is the whole reason they exist -- app.c calls both
 * unconditionally on the WH_BOOT_LIVE path and that image must still link.
 *
 * They fail, they do not return zero. A capture init that returned WH_AUDIO_OK would leave app.c
 * handing an empty mel ring to a scheduler that is not there; a scheduler that returned
 * WH_STAGE_OK would reach finish() with WH_STATUS_DONE and a result block full of plausible
 * zeros. WH_LIVE_E_UNIMPL maps to WH_FAIL_UNIMPL through wh_engine_stage_status(), so an image
 * asked for live mode that cannot do it says exactly that.
  */
__attribute__((weak)) int wh_live_capture_init(void)
{
    return WH_LIVE_E_UNIMPL;
}

__attribute__((weak)) int wh_live_run(wh_stage_ctx *ctx)
{
    (void)ctx;
    return WH_LIVE_E_UNIMPL;
}
