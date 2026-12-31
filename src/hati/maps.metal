#include <metal_stdlib>
using namespace metal;

// One thread owns a pixel. Later dispatches resume its previous winner.
kernel void winners(device const float *signal [[buffer(0)]],
                    device const float *weight [[buffer(1)]],
                    device const int2 *paths [[buffer(2)]],
                    constant uint4 &shape [[buffer(3)]],
                    constant float2 &cuts [[buffer(4)]],
                    device float *best [[buffer(5)]],
                    device int *index [[buffer(6)]],
                    device float *flux [[buffer(7)]],
                    device float *coverage [[buffer(8)]],
                    constant uint &start [[buffer(9)]],
                    uint2 xy [[thread_position_in_grid]]) {
    uint w = shape.x, h = shape.y, n = shape.z;
    uint pixel = xy.y * w + xy.x;
    float high = start ? best[pixel] : -INFINITY;
    int winner = start ? index[pixel] : -1;
    float value = start ? flux[pixel] : 0;
    float support = start ? coverage[pixel] : 0;
    for (uint k = start; k < shape.w; ++k) {
        float a = 0, b = 0;
        for (uint j = 0; j < n; ++j) {
            int2 q = int2(xy) + paths[k * n + j];
            if (uint(q.x) < w && uint(q.y) < h) {
                uint p = (j * h + q.y) * w + q.x;
                a += signal[p];
                b += weight[p];
            }
        }
        if (b <= cuts.y) continue;
        float score = a / sqrt(b);
        if (score > high) {
            high = score;
            winner = k;
            value = a / b;
            support = b / cuts.x;
        }
    }
    best[pixel] = high;
    index[pixel] = winner;
    flux[pixel] = value;
    coverage[pixel] = support;
}
