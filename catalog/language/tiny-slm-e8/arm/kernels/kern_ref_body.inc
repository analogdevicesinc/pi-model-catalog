/* Scalar bodies included twice by kern_ref.c: once under strict FP, once under fast math with
 * E8REF() adding the _fm suffix. Transcribed from llm.h quantize_act and matvec_q8_range. */

void E8REF(quantize_act)(const float *x, int n, int8_t *xq, float *x_scale)
{
    float xmax = 1e-8f;
    for (int j = 0; j < n; j++) { float a = fabsf(x[j]); if (a > xmax) xmax = a; }
    float inv = 127.f / xmax;
    for (int j = 0; j < n; j++) {
        int q = (int)lrintf(x[j] * inv);
        xq[j] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
    }
    *x_scale = xmax / 127.f;
}

void E8REF(matvec_q8_range)(const QT *t, const int8_t *xq, float x_scale, float *y,
                            int row_begin, int row_end)
{
    for (int r = row_begin; r < row_end; r++) {
        const uint8_t *row = t->codes + (size_t)r * t->row_bytes;
        const uint16_t *sc = t->scales + (size_t)r * t->n_groups;
        float acc = 0.f;
        for (int gi = 0; gi < t->n_groups; gi++) {
            int begin = gi * t->group, end = begin + t->group;
            if (end > t->cols) end = t->cols;
            int32_t g = 0;
            for (int j = begin; j < end; j++) {
                uint8_t byte = row[j >> 1];
                int code = (j & 1) ? (byte >> 4) : (byte & 0xF);
                g += (code - 8) * (int)xq[j];
            }
            acc += (float)g * half2float(sc[gi]);
        }
        y[r] = acc * x_scale;
    }
}
