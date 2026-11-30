#include "neuro_3d_core.h"

// Logarithmic Photoreceptor Transduction Look-Up Table (256 entries)
// Maps 8-bit [0..255] to fixed-point log values
static const ap_uint<8> LOG_LUT[256] = {
    0,   18,  29,  36,  42,  47,  51,  55,  58,  61,  64,  66,  69,  71,  73,  75,
    77,  79,  80,  82,  84,  85,  87,  88,  89,  91,  92,  93,  95,  96,  97,  98,
    99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114,
   115, 116, 116, 117, 118, 119, 120, 121, 121, 122, 123, 124, 124, 125, 126, 127,
   127, 128, 129, 130, 130, 131, 132, 132, 133, 134, 134, 135, 136, 136, 137, 138,
   138, 139, 140, 140, 141, 141, 142, 143, 143, 144, 144, 145, 146, 146, 147, 147,
   148, 149, 149, 150, 150, 151, 151, 152, 153, 153, 154, 154, 155, 155, 156, 156,
   157, 157, 158, 159, 159, 160, 160, 161, 161, 162, 162, 163, 163, 164, 164, 165,
   165, 166, 166, 167, 167, 168, 168, 169, 169, 170, 170, 171, 171, 172, 172, 173,
   173, 174, 174, 175, 175, 176, 176, 177, 177, 178, 178, 179, 179, 180, 180, 181,
   181, 182, 182, 182, 183, 183, 184, 184, 185, 185, 186, 186, 187, 187, 188, 188,
   188, 189, 189, 190, 190, 191, 191, 192, 192, 193, 193, 193, 194, 194, 195, 195,
   196, 196, 196, 197, 197, 198, 198, 199, 199, 199, 200, 200, 201, 201, 202, 202,
   202, 203, 203, 204, 204, 205, 205, 205, 206, 206, 207, 207, 207, 208, 208, 209,
   209, 210, 210, 210, 211, 211, 212, 212, 212, 213, 213, 214, 214, 214, 215, 215,
   216, 216, 216, 217, 217, 218, 218, 218, 219, 219, 220, 220, 220, 221, 221, 255
};

void neuro_3d_core(
    video_stream_t& stream_in,
    video_stream_t& stream_out,
    ap_uint<16> width,
    ap_uint<16> height,
    ap_uint<8>  dvs_threshold,
    ap_uint<8>  max_disparity,
    ap_uint<8>  strength_factor,
    ap_uint<1>  invert_depth,
    ap_uint<1>  bypass_mode
) {
    // AXI-Stream interfaces
    #pragma HLS INTERFACE axis port=stream_in
    #pragma HLS INTERFACE axis port=stream_out

    // AXI-Lite register control interface (mapped into PYNQ Python memory space)
    #pragma HLS INTERFACE s_axilite port=width           bundle=CTRL_BUS
    #pragma HLS INTERFACE s_axilite port=height          bundle=CTRL_BUS
    #pragma HLS INTERFACE s_axilite port=dvs_threshold   bundle=CTRL_BUS
    #pragma HLS INTERFACE s_axilite port=max_disparity   bundle=CTRL_BUS
    #pragma HLS INTERFACE s_axilite port=strength_factor bundle=CTRL_BUS
    #pragma HLS INTERFACE s_axilite port=invert_depth    bundle=CTRL_BUS
    #pragma HLS INTERFACE s_axilite port=bypass_mode     bundle=CTRL_BUS
    #pragma HLS INTERFACE s_axilite port=return          bundle=CTRL_BUS

    // On-chip BRAM line buffers for previous frame log-luminance and disparity shift
    static ap_uint<8> prev_log_line[MAX_WIDTH];
    #pragma HLS RESOURCE variable=prev_log_line core=RAM_2P_BRAM

    // FIFO line buffer for stereoscopic pixel shifting (disparity window: up to 32 pixels)
    static ap_uint<24> shift_fifo[32];
    #pragma HLS ARRAY_PARTITION variable=shift_fifo complete dim=1

    // Temporal decaying time surface register
    static ap_uint<8> time_surface_line[MAX_WIDTH];
    #pragma HLS RESOURCE variable=time_surface_line core=RAM_2P_BRAM

    ROW_LOOP: for (ap_uint<16> y = 0; y < height; y++) {
        #pragma HLS LOOP_TRIPCOUNT min=480 max=720 avg=720

        // Vertical biological ground-plane perspective gradient: (y * 255) / height
        ap_uint<16> y_scaled = (ap_uint<32>(y) * 255) / height;
        ap_uint<8> perspective_depth = (y_scaled > 255) ? ap_uint<8>(255) : ap_uint<8>(y_scaled);

        COL_LOOP: for (ap_uint<16> x = 0; x < width; x++) {
            #pragma HLS LOOP_TRIPCOUNT min=640 max=1280 avg=1280
            #pragma HLS PIPELINE II=1

            video_pixel_t in_pixel = stream_in.read();

            ap_uint<8> r = in_pixel.data.range(23, 16);
            ap_uint<8> g = in_pixel.data.range(15, 8);
            ap_uint<8> b = in_pixel.data.range(7, 0);

            // Compute luminance: Y = (R*77 + G*150 + B*29) >> 8
            ap_uint<8> gray = (ap_uint<16>(r)*77 + ap_uint<16>(g)*150 + ap_uint<16>(b)*29) >> 8;

            // Step 1: Retinal Logarithmic Photoreceptor Transduction
            ap_uint<8> log_curr = LOG_LUT[gray];
            ap_uint<8> log_prev = prev_log_line[x];
            prev_log_line[x] = log_curr;

            // Step 2: Asynchronous DVS Temporal Contrast Event Generation
            ap_int<9> diff = ap_int<9>(log_curr) - ap_int<9>(log_prev);
            ap_uint<1> on_spike  = (diff > ap_int<9>(dvs_threshold)) ? 1 : 0;
            ap_uint<1> off_spike = (diff < -ap_int<9>(dvs_threshold)) ? 1 : 0;
            ap_uint<1> event_active = on_spike | off_spike;

            // Step 3: Exponential Time Surface Decay (Bit-Shift approximation: -1/16 per step)
            ap_uint<8> prev_surface = time_surface_line[x];
            ap_uint<8> decayed = prev_surface - (prev_surface >> 4);
            ap_uint<8> current_surface = (event_active) ? ap_uint<8>(255) : decayed;
            time_surface_line[x] = current_surface;

            // Step 4: Cortical Depth Fusion
            // Depth = 0.55 * Perspective + 0.45 * Time Surface Motion
            ap_uint<16> fused_depth = (ap_uint<16>(perspective_depth) * 140 + ap_uint<16>(current_surface) * 115) >> 8;
            ap_uint<8> depth_val = (fused_depth > 255) ? ap_uint<8>(255) : ap_uint<8>(fused_depth);

            if (invert_depth) {
                depth_val = 255 - depth_val;
            }

            // Step 5: Disparity Shift Calculation
            // disparity = (depth * max_disparity * strength) >> 15
            ap_uint<32> disp_calc = (ap_uint<32>(depth_val) * max_disparity * strength_factor);
            ap_uint<8> disp = (disp_calc >> 14); // normalized to max disparity
            if (disp > 31) disp = 31;

            // Shift FIFO for stereoscopic separation
            for (int k = 31; k > 0; k--) {
                #pragma HLS UNROLL
                shift_fifo[k] = shift_fifo[k-1];
            }
            shift_fifo[0] = in_pixel.data;

            // Left Eye = Red channel from Current Pixel
            // Right Eye = Cyan (Green/Blue) from Shifted Pixel
            ap_uint<24> shifted_data = shift_fifo[disp];
            ap_uint<8> right_g = shifted_data.range(15, 8);
            ap_uint<8> right_b = shifted_data.range(7, 0);

            // Red/Cyan Anaglyph Generation
            video_pixel_t out_pixel;
            out_pixel.user = in_pixel.user;
            out_pixel.last = in_pixel.last;

            if (bypass_mode) {
                out_pixel.data = in_pixel.data;
            } else {
                // Red = Left Eye (R), Green = Right Eye (G), Blue = Right Eye (B)
                out_pixel.data = (ap_uint<24>(r) << 16) | (ap_uint<24>(right_g) << 8) | ap_uint<24>(right_b);
            }

            stream_out.write(out_pixel);
        }
    }
}

