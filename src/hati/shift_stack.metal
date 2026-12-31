#include <metal_stdlib>
using namespace metal;

// A missing tap contributes neither signal nor support. The host zeros invalid
// data before upload, so we never interpolate NaNs or read outside the cube.
inline float2 pixel(device const float *data, device const uchar *valid,
                    int x, int y, uint frame, uint4 d) {
    if (uint(x) >= d.x || uint(y) >= d.y) return float2(0);
    uint j = (frame*d.y+uint(y))*d.x+uint(x);
    return float2(data[j], d.w ? float(valid[j]) : 1.0f);
}

inline float2 row(device const float *data, device const uchar *valid,
                  int x, int y, float a, uint frame, uint4 d) {
    return mix(pixel(data,valid,x,y,frame,d),
               pixel(data,valid,x+1,y,frame,d),a);
}

// Order the grid by trial first to reuse image tiles across nearby trajectories.
// d = width, height, frames, has_mask. motion = dx, dy, frame weight, frame variance.
kernel void accumulate(device const float *data [[buffer(0)]],
                       device const uchar *valid [[buffer(1)]],
                       constant float4 *motion [[buffer(2)]],
                       device float2 *out [[buffer(3)]],
                       device float *coverage [[buffer(4)]],
                       constant uint4 &d [[buffer(5)]],
                       constant float4 &response [[buffer(6)]],
                       uint3 p [[thread_position_in_grid]]) {
    p.y += uint(response.w) / 4;
    p.z += uint(response.w);
    uint x = 4*p.y;
    float4 sum = 0, gain = 0, count = 0;
    for (uint i=0; i<d.z; ++i) {
        float4 m = motion[p.x*d.z+i];
        int2 q = int2(x,p.z)+int2(m.xy);
        if (uint(q.y)>=d.y || q.x<=-4 || q.x>=int(d.x)) continue;
        if (q.x>=0 && uint(q.x+3)<d.x) {
            uint j = (i*d.y+q.y)*d.x+q.x;
            float4 ok = d.w ? float4(*((device const packed_uchar4 *)(valid+j))) : float4(1);
            sum += m.z * float4(*((device const packed_float4 *)(data+j)));
            gain += m.z * ok;
            count += ok;
        } else {
            for (int r=0; r<4; ++r) {
                float2 tap = pixel(data,valid,q.x+r,q.y,i,d);
                sum[r] += m.z*tap.x;
                gain[r] += m.z*tap.y;
                count[r] += tap.y;
            }
        }
    }
    uint k = (p.x*d.y+p.z)*d.x+x;
    for(uint r=0; r<4 && x+r<d.x; ++r) {
        out[k+r]=float2(sum[r],gain[r]);
        coverage[k+r]=count[r]/float(d.z);
    }
}

kernel void weighted(device const float *data [[buffer(0)]],
                     device const uchar *valid [[buffer(1)]],
                     constant float4 *motion [[buffer(2)]],
                     device float2 *out [[buffer(3)]],
                     device float *coverage [[buffer(4)]],
                     constant uint4 &d [[buffer(5)]],
                     constant float4 &response [[buffer(6)]],
                     uint3 p [[thread_position_in_grid]]) {
    // Adjacent output rows share the middle interpolation.
    p.y += uint(response.w);
    p.z += uint(response.w) / 2;
    uint y = 2*p.z;
    float2 top = 0, bottom = 0, count = 0;
    for (uint i=0; i<d.z; ++i) {
        float4 m = motion[p.x*d.z+i];
        float2 lo = floor(m.xy), a = m.xy-lo;
        int2 q = int2(p.y,y)+int2(lo);
        // Interior pairs need just one bounds check, even for masked data.
        if (uint(q.x)<d.x-1 && q.y>=0 && uint(q.y+2)<d.y) {
            uint j = (i*d.y+q.y+1)*d.x+q.x;
            float t = mix(data[j-d.x],data[j-d.x+1],a.x);
            float c = mix(data[j],data[j+1],a.x);
            float b = mix(data[j+d.x],data[j+d.x+1],a.x);
            float2 ok = 1;
            if (d.w) {
                float u = mix(float(valid[j-d.x]),float(valid[j-d.x+1]),a.x);
                float v = mix(float(valid[j]),float(valid[j+1]),a.x);
                float w = mix(float(valid[j+d.x]),float(valid[j+d.x+1]),a.x);
                ok = mix(float2(u,v),float2(v,w),a.y);
            }
            top += m.z*float2(mix(t,c,a.y),ok.x);
            bottom += m.z*float2(mix(c,b,a.y),ok.y);
            count += ok;
            continue;
        }
        if (q.x < -1 || q.y < -2 || q.x>=int(d.x) || q.y>=int(d.y)) continue;
        float2 mid = row(data,valid,q.x,q.y+1,a.x,i,d);
        float2 u = mix(row(data,valid,q.x,q.y,a.x,i,d),mid,a.y);
        float2 v = mix(mid,row(data,valid,q.x,q.y+2,a.x,i,d),a.y);
        top += m.z*u;
        bottom += m.z*v;
        count += float2(u.y,v.y);
    }
    uint k = (p.x*d.y+y)*d.x+p.y;
    out[k] = top;
    coverage[k] = count.x/float(d.z);
    if (y+1<d.y) {
        out[k+d.x] = bottom;
        coverage[k+d.x] = count.y/float(d.z);
    }
}

// In an unmasked search with complete vertical support, every row in a
// column has the same normalization. Reuse the middle column of each
// three-pixel load and the last row of each interpolation. The host checks
// vertical bounds for the full 2 x 16 block including the extra input row.
kernel void column_pairs(device const float *data [[buffer(0)]],
                     device const uchar *valid [[buffer(1)]],
                     constant float4 *motion [[buffer(2)]],
                     device float2 *out [[buffer(3)]],
                     device float *coverage [[buffer(4)]],
                     constant uint4 &d [[buffer(5)]],
                     constant float4 &response [[buffer(6)]],
                     uint3 p [[thread_position_in_grid]]) {
    constexpr uint H=16, W=2;
    uint x = p.y*W+uint(response.w), y = p.z*H+uint(response.w);
    float2 sum[H]={};
    float2 gain=0, count=0;
    for (uint i=0; i<d.z; ++i) {
        float4 m=motion[p.x*d.z+i];
        float2 lo=floor(m.xy), f=m.xy-lo;
        int2 q = int2(x,y)+int2(lo);
        if (uint(q.x)<d.x-W) {
            uint j=(i*d.y+q.y)*d.x+q.x;
            float2 last=0;
            #pragma unroll
            for (uint r=0;r<=H;r++) {
                float3 v = *((device const packed_float3 *)(data+j));
                float2 cur = mix(v.xy,v.yz,f.x);
                if (r) sum[r-1] += m.z*mix(last,cur,f.y);
                last=cur;
                j+=d.x;
            }
            gain+=m.z;
            count+=1;
        } else if (q.x>=-int(W) && q.x<int(d.x)) {
            #pragma unroll
            for (uint c=0;c<W;c++) {
                float2 prev = row(data,valid,q.x+int(c),q.y,f.x,i,d);
                gain[c] += m.z*prev.y;
                count[c] += prev.y;
                #pragma unroll
                for (uint r=0;r<H;r++) {
                    float2 cur = row(data,valid,q.x+int(c),q.y+int(r)+1,f.x,i,d);
                    sum[r][c] += m.z*mix(prev.x,cur.x,f.y);
                    prev=cur;
                }
            }
        }
    }
    uint k=(p.x*d.y+y)*d.x+x;
    #pragma unroll
    for(uint r=0;r<H;r++) {
        #pragma unroll
        for(uint c=0;c<W;c++) {
            uint j=k+r*d.x+c;
            out[j]=float2(sum[r][c],gain[c]);
            coverage[j]=count[c]/float(d.z);
        }
    }
}

// Convolve signal and support together. The final ratio preserves flat fields
// even at a truncated image boundary or beside a hole in the mask.
kernel void smooth(device const float2 *src [[buffer(0)]],
                   device float2 *dst [[buffer(1)]],
                   constant float *g [[buffer(2)]],
                   constant uint4 &d [[buffer(3)]],
                   constant uint2 &axis [[buffer(4)]],
                   device float *coverage [[buffer(5)]],
                   constant float4 &response [[buffer(6)]],
                   uint3 p [[thread_position_in_grid]]) {
    // Each pass reads only the initialized rectangle. Its outer halo is
    // discarded before peak selection. For full maps the inset is zero.
    uint inset = uint(response.w);
    uint x = axis.x ? p.x : p.y;
    uint n = (axis.x ? d.x : d.y) - 2*inset;
    p.xy += inset;
    uint k = (p.z*d.y+p.y)*d.x+p.x;
    uint step = axis.x ? 1 : d.x;
    float2 sum = src[k]*g[0];
    if (axis.y==4 && x>=4 && x+4<n) {
        #pragma unroll
        for(uint i=1; i<=4; ++i)
            sum += (src[k-i*step]+src[k+i*step])*g[i];
    } else for (uint i=1; i<=axis.y; ++i) {
        float2 lo = x>=i ? src[k-i*step] : float2(0);
        float2 hi = x+i<n ? src[k+i*step] : float2(0);
        sum += (lo+hi)*g[i];
    }
    if (axis.x && response.x > 0) {
        // Coverage is only needed at the center. Reuse it for the output.
        float c = coverage[k];
        coverage[k] = c>0 && c>=response.y && sum.y>0 ? (sum.x/sum.y)*response.x : response.z;
    } else {
        dst[k] = sum;
    }
}

// Reduce interleaved strips on the GPU. The host breaks ties by raster index.
kernel void peaks(device const float *scores [[buffer(0)]],
                  device uint2 *partial [[buffer(1)]],
                  constant uint4 &d [[buffer(2)]],
                  constant uint &border [[buffer(3)]],
                  uint2 p [[thread_position_in_grid]],
                  uint2 grid [[threads_per_grid]]) {
    uint width=d.x-2*border, height=d.y-2*border;
    float best=-INFINITY;
    uint index=0;
    for (uint j=p.x; j<width*height; j+=grid.x) {
        uint k = (j/width+border)*d.x + j%width+border;
        float v = scores[p.y*d.x*d.y+k];
        if (v>best) { best=v; index=k; }
    }
    partial[p.y*grid.x+p.x]=uint2(as_type<uint>(best),index);
}

// After bilinear sampling, adjacent outputs share detector pixels. The four
// channels hold variance, twice the horizontal and vertical covariances, and
// four times the diagonal covariance. Both diagonals share the same pixel.
inline float input_noise(device const float *variance, device const uchar *valid,
                         int x, int y, uint i, uint4 d, bool mapped, float frame_var) {
    if (uint(x)>=d.x || uint(y)>=d.y) return 0;
    uint j=(i*d.y+y)*d.x+x;
    if (d.w && !valid[j]) return 0;
    return mapped ? variance[j] : frame_var;
}

kernel void moments(device const float *variance [[buffer(0)]],
                    device const uchar *valid [[buffer(1)]],
                    constant float4 *motion [[buffer(2)]],
                    device float4 *out [[buffer(3)]],
                    constant uint4 &d [[buffer(4)]],
                    constant uint2 &params [[buffer(5)]],
                    uint3 p [[thread_position_in_grid]]) {
    float4 sum=0;
    for (uint i=0; i<d.z; ++i) {
        float4 m=motion[p.x*d.z+i];
        float2 lo=floor(m.xy), a=m.xy-lo, b=1-a;
        int2 q=int2(p.yz)+int2(lo);
        if (q.x < -1 || q.y < -1 || q.x>=int(d.x) || q.y>=int(d.y)) continue;
        float4 v;
        if (!d.w && !params.y && q.x>=0 && q.y>=0 &&
            uint(q.x+1)<d.x && uint(q.y+1)<d.y) {
            v=float4(m.w);
        } else {
            v.x=input_noise(variance,valid,q.x,q.y,i,d,params.y,m.w);
            v.y=input_noise(variance,valid,q.x+1,q.y,i,d,params.y,m.w);
            v.z=input_noise(variance,valid,q.x,q.y+1,i,d,params.y,m.w);
            v.w=input_noise(variance,valid,q.x+1,q.y+1,i,d,params.y,m.w);
        }
        float2 cross=2*a*b;
        float2 left=v.xz*(b.x*b.x)+v.yw*(a.x*a.x);
        float2 right=v.yw*cross.x;
        sum+=m.z*m.z*float4(left.x*(b.y*b.y)+left.y*(a.y*a.y),
                             right.x*(b.y*b.y)+right.y*(a.y*a.y),
                             left.y*cross.y,right.y*cross.y);
    }
    out[(p.x*d.y+p.z)*d.x+p.y]=sum;
}

// A pair of neighbors contributes g[k]*g[k+1] only when both samples
// are inside the intermediate image. This matters even with shifted edges.
kernel void vertical_noise(device const float4 *src [[buffer(0)]],
                           device float2 *dst [[buffer(1)]],
                           constant float *g [[buffer(2)]],
                           constant uint4 &d [[buffer(3)]],
                           constant uint2 &params [[buffer(4)]],
                           uint3 p [[thread_position_in_grid]]) {
    uint k=(p.z*d.y+p.y)*d.x+p.x;
    int lo=-min(int(params.x),int(p.y)), hi=min(int(params.x),int(d.y-p.y-1));
    float2 sum=0;
    for (int j=lo; j<=hi; ++j) {
        float4 v=src[k+j*d.x];
        float w=g[abs(j)];
        sum+=v.xy*(w*w);
        if (j<hi) sum+=v.zw*(w*g[abs(j+1)]);
    }
    dst[k]=sum;
}

kernel void finish_noise(device const float2 *src [[buffer(0)]],
                         device float2 *signal [[buffer(1)]],
                         constant float *g [[buffer(2)]],
                         constant uint4 &d [[buffer(3)]],
                         constant uint2 &params [[buffer(4)]],
                         device const float *coverage [[buffer(5)]],
                         constant float4 &response [[buffer(6)]],
                         uint3 p [[thread_position_in_grid]]) {
    uint k=(p.z*d.y+p.y)*d.x+p.x;
    float2 s=signal[k];
    if (coverage[k]<=0 || coverage[k]<response.y || s.y<=0) {
        signal[k]=float2(NAN);
        return;
    }
    int lo=-min(int(params.x),int(p.x)), hi=min(int(params.x),int(d.x-p.x-1));
    float sum=0;
    for (int j=lo; j<=hi; ++j) {
        float2 v=src[k+j];
        float w=g[abs(j)];
        sum+=v.x*(w*w);
        if (j<hi) sum+=v.y*(w*g[abs(j+1)]);
    }
    signal[k]=float2(s.x/s.y,(sum/s.y)/s.y);
}

// Iterative clipping needs only the intersection of earlier accepted intervals.
// With zero iterations, identify the brightest sample and skip it on the last pass.
kernel void robust_stack(device const float *data [[buffer(0)]],
                         device const float *weight [[buffer(1)]],
                         device const int2 *offset [[buffer(2)]],
                         constant uint4 &d [[buffer(3)]],
                         constant float &sigma [[buffer(4)]],
                         device float *mean [[buffer(5)]],
                         device uint *used [[buffer(6)]],
                         device uint *rejected [[buffer(7)]],
                         uint2 xy [[thread_position_in_grid]]) {
    float lo = -MAXFLOAT, hi = MAXFLOAT, brightest = -MAXFLOAT;
    uint skip = d.z, initial = 0, previous = d.z + 1;
    for (uint pass = 0; pass <= max(d.w, 1u); ++pass) {
        bool finish = pass == max(d.w, 1u);
        uint count = 0;
        float center = 0, m2 = 0, signal = 0, mass = 0;
        for (uint j = 0; j < d.z; ++j) {
            int2 q = int2(xy) + offset[j];
            if (uint(q.x) >= d.x || uint(q.y) >= d.y || j == skip) continue;
            uint i = (j * d.y + q.y) * d.x + q.x;
            float v = data[i], w = weight[i];
            if (w == 0 || v < lo || v > hi) continue;
            ++count;
            signal += v * w;
            mass += w;
            if (d.w == 0 && !finish) {
                if (skip == d.z || v > brightest) {
                    brightest = v;
                    skip = j;
                }
            } else if (!finish) {
                float delta = v - center;
                center += delta / count;
                m2 += delta * (v - center);
            }
        }
        if (!pass) initial = count;
        if (finish || count == previous || count == 0) {
            uint i = xy.y * d.x + xy.x;
            mean[i] = mass > 0 ? signal / mass : 0;
            used[i] = count;
            rejected[i] = initial - count;
            return;
        }
        previous = count;
        if (d.w) {
            float limit = sigma * sqrt(max(0.f, m2 / count));
            lo = max(lo, center - limit);
            hi = min(hi, center + limit);
        }
    }
}
