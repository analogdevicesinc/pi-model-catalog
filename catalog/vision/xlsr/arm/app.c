/* Copyright © 2026 Analog Devices, Inc. */
/*
 * XLSR x4 super-resolution firmware.
 *
 * Reads a 128x128 RGB low-res tile from the camera/ISP, runs XLSR to upscale
 * x4, and writes the 512x512 result into an HWC framebuffer tile. Prints one
 * UART line per frame with the mean output byte so an operator can confirm the
 * upscaler is live.
 *
 * The program takes a float input and returns int8 codes. The uint8 tile is
 * repacked to CHW and scaled to [0, 1] for the call, and the runtime quantizes
 * it for the NPU. The 3x512x512 result comes back as int8 codes, and
 * xl_postprocess turns each code into a uint8 pixel of the HWC tile with the
 * scale and zero point from pre_post.h. The float input is consumed before the
 * codes come back, so the two share one buffer; with the low-res tile and the
 * HWC tile, that is every copy of the image the app holds.
 *
 * Sample mode (E8_SAMPLE_MODE) runs python/demo.py's measurement on the host's
 * image instead of a camera tile: the centre square resized to a 512x512
 * reference, that reference reduced to the 128x128 input, and the PSNR of the
 * super-resolved pixels and of a bicubic upscale against the reference, both
 * read without a 512x512 tile of their own. It holds the reference in place of
 * the HWC tile.
 */

#include <stdint.h>
#include <stdio.h>
#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"

#ifdef E8_SAMPLE_MODE
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"
#endif

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

static xl_lr_t lr;
static union {
    xl_input_t  input;     /* until et_method_set_input_float copies it */
    xl_output_t net_out;   /* from et_method_get_output_int8 on */
} io;
#ifdef E8_SAMPLE_MODE
static xl_hr_t ref;
#else
static xl_hr_t hr;
#endif

int main(void) {
    board_init();
    board_uart_printf("xlsr v1.0 x%d super-resolver\r\n", XL_SCALE);
    board_camera_init(XL_IN_W, XL_IN_H);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (!program) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");
    if (!method) {
        board_uart_printf("method 'forward' missing\r\n");
        return 1;
    }

    board_uart_printf("ready (in=%dx%d out=%dx%d)\r\n",
                      XL_IN_W, XL_IN_H, XL_OUT_W, XL_OUT_H);

    const uint32_t in_n  = (uint32_t)(XL_C * XL_IN_H * XL_IN_W);
    const uint32_t out_n = (uint32_t)(XL_C * XL_OUT_H * XL_OUT_W);
    uint32_t frame = 0;

    while (1) {
#ifdef E8_SAMPLE_MODE
        {
            /* The host's image at its own size: the demo's reference and its
             * 128x128 reduction, as OpenCV computes them. */
            uint32_t w = 0, h = 0;
            const uint8_t *img = (const uint8_t *)e8fw_input(NULL, NULL, &w, &h);
            if (xl_reference(img, w, h, &ref) != 0)
                e8fw_fail(E8FW_ERR_INPUT, w, "empty image");
            xl_area_down(&ref, &lr);
        }
#else
        if (board_camera_read_frame((void *)&lr) != 0) continue;
#endif

        /* The program's input tensor is RGB CHW in [0, 1]: the graph's own
         * input scale is 1/255, so the runtime's quantize step turns the float
         * back into the int8 codes the NPU reads. */
        xl_preprocess(&lr, &io.input);

        et_method_set_input_float(method, 0, &io.input.chw[0][0][0], in_n);
        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("infer fail frame=%u\r\n", (unsigned)frame);
#ifdef E8_SAMPLE_MODE
            e8fw_fail(E8FW_ERR_EXECUTE, 0, "forward failed");
#endif
            continue;
        }
        et_method_get_output_int8(method, 0, &io.net_out.chw[0][0][0], out_n);

#ifdef E8_SAMPLE_MODE
        uint64_t acc = 0;
        const double psnr = xl_psnr_sr(&io.net_out, &ref, &acc);
#else
        const uint64_t acc = xl_postprocess(&io.net_out, &hr);
#endif

        const unsigned mean = (unsigned)(acc / out_n);
        board_uart_printf("frame=%u upscaled %dx%d mean=%u\r\n",
                          (unsigned)frame, XL_OUT_W, XL_OUT_H, mean);
#ifdef E8_SAMPLE_MODE
        {
            /* One image: PSNR against the reference, beside the bicubic
             * upscale's, as python/demo.py reports them. */
            const double bicubic = xl_psnr_bicubic(&lr, &ref);
            e8fw_result_printf("\"answer\":%.4f,\"score\":%.4f,\"bicubic_psnr_db\":%.4f,"
                               "\"psnr_gain_db\":%.4f,\"mean\":%u",
                               psnr, psnr, bicubic, psnr - bicubic, mean);
            e8fw_finish();
        }
#endif
        frame++;
    }
    return 0;
}
