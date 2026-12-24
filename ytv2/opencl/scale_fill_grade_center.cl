/*
 * Project YT Mali OpenCL fast path.
 * Input: NV12 software frames after CFR normalization.
 * Output: 1920x1080 NV12, center-cropped to 16:9, horror contrast/saturation,
 *         brightness and vignette, ready for hwdownload + H.264 MediaCodec.
 *
 * This is intentionally restricted to 720p-class landscape inputs. 4K/1080p,
 * portrait, rotated/SAR-ambiguous, stabilized, and non-centred shots stay on
 * the established Lanczos CPU path.
 */
__kernel void scale_fill_grade_bilinear(__write_only image2d_t dst,
                                        unsigned int index,
                                        __read_only image2d_t src)
{
    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE |
                          CLK_FILTER_LINEAR |
                          CLK_ADDRESS_CLAMP_TO_EDGE;
    int2 p = (int2)(get_global_id(0), get_global_id(1));
    int2 od = get_image_dim(dst);
    int2 id = get_image_dim(src);

    float source_ratio = (float)id.x / (float)id.y;
    float target_ratio = (float)od.x / (float)od.y;
    float2 crop = (float2)(0.0f, 0.0f);
    float2 extent = convert_float2(id);
    if (source_ratio > target_ratio) {
        extent.x = (float)id.y * target_ratio;
        crop.x = ((float)id.x - extent.x) * 0.5f;
    } else if (source_ratio < target_ratio) {
        extent.y = (float)id.x / target_ratio;
        crop.y = ((float)id.y - extent.y) * 0.5f;
    }

    float2 sample_pos = crop +
        (convert_float2(p) + 0.5f) * extent / convert_float2(od);
    float4 value = read_imagef(src, smp, sample_pos);

    /* Same 16:9 radial vignette geometry for both NV12 planes. */
    int lx = (od.x >= 1920) ? p.x : (p.x << 1);
    int ly = (od.y >= 1080) ? p.y : (p.y << 1);
    float dx = (float)lx - 960.0f;
    float dy = (float)ly - 540.0f;
    float r2 = (dx * dx + dy * dy) * (1.0f / 1213200.0f);
    float vignette = 0.0f;
    if (r2 <= 1.0f) {
        /* Polynomial approximation of cos(PI/5 * radius)^4. */
        float x2 = 0.394784176f * r2;
        float c = 1.0f + x2 * (-0.5f + x2 *
                  (0.041666667f + x2 *
                  (-0.001388889f + x2 * 0.000024802f)));
        vignette = c * c * c * c;
    }

    if (od.x >= 1920 && od.y >= 1080) {
        /* Luma: contrast 1.08, brightness -0.01, then vignette. */
        int sample = convert_int_rte(value.x * 255.0f);
        int graded = clamp(((sample * 4423) >> 12) - 14, 0, 255);
        value.x = clamp(floor(vignette * (float)graded + 0.5f) *
                        (1.0f / 255.0f), 0.0f, 1.0f);
    } else {
        /* Chroma: saturation 0.88 about the 8-bit neutral midpoint. */
        int u = convert_int_rte(value.x * 255.0f);
        int v = convert_int_rte(value.y * 255.0f);
        int graded_u = clamp(((u * 3604) >> 12) + 15, 0, 255);
        int graded_v = clamp(((v * 3604) >> 12) + 15, 0, 255);
        value.x = clamp(floor(vignette * (float)(graded_u - 127) + 127.5f) *
                        (1.0f / 255.0f), 0.0f, 1.0f);
        value.y = clamp(floor(vignette * (float)(graded_v - 127) + 127.5f) *
                        (1.0f / 255.0f), 0.0f, 1.0f);
    }
    write_imagef(dst, p, value);
}
