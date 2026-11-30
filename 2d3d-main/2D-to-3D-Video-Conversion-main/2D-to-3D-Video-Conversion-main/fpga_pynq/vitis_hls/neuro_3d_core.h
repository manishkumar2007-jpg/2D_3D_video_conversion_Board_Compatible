#ifndef NEURO_3D_CORE_H
#define NEURO_3D_CORE_H

#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_stream.h>
#include <ap_axi_sdata.h>

// Standard 24-bit RGB AXI-Stream pixel (8-bit R, 8-bit G, 8-bit B)
typedef ap_axiu<24, 1, 1, 1> video_pixel_t;
typedef hls::stream<video_pixel_t> video_stream_t;

// Maximum supported frame dimensions on PYNQ-Z2
#define MAX_WIDTH  1280
#define MAX_HEIGHT 720

// Fixed-point type for neuromorphic calculations (8-bit integer, 8-bit fraction)
typedef ap_ufixed<16, 8> ufixed16_t;
typedef ap_fixed<16, 8>  sfixed16_t;

// Configuration control registers mapped via AXI-Lite
struct NeuroConfig {
    ap_uint<8>  dvs_threshold;     // Retinal contrast threshold (e.g. 25/255)
    ap_uint<8>  max_disparity;     // Maximum 3D pixel shift (e.g. 15 px)
    ap_uint<8>  strength_factor;   // 3D strength multiplier (e.g. 100 = 1.0x)
    ap_uint<1>  invert_depth;      // Invert foreground/background
    ap_uint<1>  bypass_mode;       // Pass-through 2D video without 3D
};

// Main HLS Top Function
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
);

#endif // NEURO_3D_CORE_H

