// Apple Metal implementation of the interpolated time-domain mode sum.
//
// This follows the organisation of the CPU / CUDA summation in interpolate.cu:
//  * The host evaluates the three base phases of each output sample in double precision and
//    reduces them modulo 2 pi, so the GPU only ever sees phases of a few hundred radians.
//  * The GPU runs one thread per output sample, which loops over the modes (sorted by
//    (m, k, n, l)). The phasor exp(-i phase) of a mode is advanced from that of the previous mode
//    when the two share (m, k) and n increases by 1 or 2, and reused when they share (m, k, n).
//  * The amplitude cubics are evaluated in the normalised knot coordinate s.
//
// Metal has no double-precision type, so there are two kernels:
//  * few_td_sum_single does everything after the phase reduction in single precision, as the
//    ``Real = float`` summation of interpolate.cu does. Chunks of modes are summed in single
//    precision and added to a compensated (two-float) total.
//  * few_td_sum_double uses double-single arithmetic (unevaluated sums of two floats, ~48
//    significant bits) throughout, standing in for the ``Real = double`` summation.
// Each has a variant summing the time derivative of the waveform (each mode amplitude A replaced
// by dA/dt - i A dPhi/dt), for which the host also supplies the base phase rates of each sample.
// All return each sample as (high, low) float pairs, which the host adds to the waveform in
// double precision.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <dispatch/dispatch.h>

#include "metal_sum.hh"

namespace {

// Samples prepared at a time, small enough for the working arrays to sit in the L1 cache.
constexpr std::size_t kHostChunk = 512;

// The output samples are processed in batches, each one command buffer. A batch is limited both
// in samples and in mode evaluations (keeping each command buffer short, as the system may abort
// GPU work that runs for too long).
//
// The host has work to do before each batch (the phases of its samples) and after it (adding its
// result to the waveform). For a waveform with few modes this takes as long as the GPU does, so:
//  * The output samples are split between up to kMaxLanes lanes, each a CPU thread working
//    through its own contiguous range of samples for the whole summation.
//  * Within a lane the batches form a pipeline: up to kPipelineDepth of them are in flight, and
//    the lane prepares its next batch while the GPU sums the earlier ones.
//  * Batches are small enough that their buffers, which a lane reuses in rotation, stay in the
//    CPU caches.
constexpr std::size_t kMaxBatchSamples = 1 << 15;
constexpr std::size_t kMinBatchSamples = 1 << 12;
constexpr std::size_t kPipelineDepth = 2;
constexpr std::size_t kMaxLanes = 8;
// a lane is only worth starting for this many samples
constexpr std::size_t kMinLaneSamples = 1 << 15;
constexpr double kSingleBatchEvaluations = 4e9;
constexpr double kDoubleBatchEvaluations = 4e8;

// phasor update codes, as in interpolate.cu
constexpr int kPhasorRestart = 0;
constexpr int kPhasorSame = 3;

thread_local std::string last_error;

struct SumContext {
  __strong id<MTLDevice> device;
  __strong id<MTLCommandQueue> queue;
  // indexed by [time derivative][single precision]
  __strong id<MTLComputePipelineState> pipelines[2][2];
};

// per-sample buffers of one batch, and the command buffer summing it (if in flight)
struct SampleSet {
  __strong id<MTLBuffer> output;
  __strong id<MTLBuffer> knots;
  __strong id<MTLBuffer> points_high;
  __strong id<MTLBuffer> points_low;
  __strong id<MTLBuffer> rates_high;
  __strong id<MTLBuffer> rates_low;
  __strong id<MTLCommandBuffer> pending;
  std::size_t start = 0;
  std::size_t count = 0;
};

struct SumParameters {
  std::uint32_t sample_count;
  std::uint32_t mode_count;
  std::uint32_t padding[2];
};

const char *metal_source = R"METAL(
#include <metal_stdlib>
using namespace metal;

#define PHASOR_RESTART 0
#define PHASOR_STEP1 1
#define PHASOR_STEP2 2
#define PHASOR_SAME 3

// modes summed in single precision before being added to the compensated total
#define SUM_CHUNK 256

struct SumParameters {
  uint sample_count;
  uint mode_count;
  uint padding[2];
};

// ---------------------------------------------------------------------------------------------
// Single precision
// ---------------------------------------------------------------------------------------------

// total (high, low) + value, keeping the rounding error of the addition in the low word
inline float2 compensated_add(float2 total, float value) {
  const float sum = total.x + value;
  const float virtual_value = sum - total.x;
  const float error = (total.x - (sum - virtual_value)) + (value - virtual_value);
  return float2(sum, total.y + error);
}

// Buffers:
//   waveform[sample]              (re high, re low, im high, im low)
//   amp_re / amp_im[knot, mode]   amplitude cubic in s: c0 + s (c1 + s (c2 + s c3))
//   ylm[mode]                     (Y+ + Y-, i (Y+ - Y-)) as (re, im, re, im)
//   mode_index[mode]              (m, k, n, phasor update code)
//   knots[sample]                 knot interval of the sample
//   points[sample]                (s, Phi_phi, Phi_theta, Phi_r), phases reduced modulo 2 pi
//   rates[sample]                 time-derivative sum only: (1 / knot interval width, and the
//                                 time derivatives of Phi_phi, Phi_theta, Phi_r)
// `derivative` is a compile-time constant in each kernel below.
inline void td_sum_single(
    device float4 *waveform,
    const device float4 *amp_re,
    const device float4 *amp_im,
    const device float4 *ylm,
    const device int4 *mode_index,
    const device uint *knots,
    const device float4 *points,
    const device float4 *rates,
    const bool derivative,
    constant SumParameters &parameters,
    uint sample) {
  if (sample >= parameters.sample_count) {
    return;
  }
  float4 rate = float4(0.0f);
  if (derivative) {
    rate = rates[sample];
  }
  const uint mode_count = parameters.mode_count;
  const uint offset = knots[sample] * mode_count;
  const float4 point = points[sample];
  const float s = point.x;

  // exp(-i Phi_r) and exp(-2i Phi_r)
  float cos_r;
  const float sin_r = sincos(point.w, cos_r);
  const float2 er1 = float2(cos_r, -sin_r);
  const float2 er2 = float2(cos_r * cos_r - sin_r * sin_r, -2.0f * sin_r * cos_r);

  // phasor of the current mode; it carries over between chunks
  float pc = 1.0f;
  float ps = 0.0f;
  float2 total_re = float2(0.0f);
  float2 total_im = float2(0.0f);
  for (uint base = 0; base < mode_count; base += SUM_CHUNK) {
    const uint end = min(base + SUM_CHUNK, mode_count);
    float part_re = 0.0f;
    float part_im = 0.0f;
    for (uint mode = base; mode < end; ++mode) {
      const int4 id = mode_index[mode];
      const float4 re = amp_re[offset + mode];
      const float4 im = amp_im[offset + mode];
      const float4 y = ylm[mode];
      float amplitude_re = re.x + s * (re.y + s * (re.z + s * re.w));
      float amplitude_im = im.x + s * (im.y + s * (im.z + s * im.w));
      if (derivative) {
        // replace A by dA/dt - i A dPhi/dt
        const float rate_re = (re.y + s * (2.0f * re.z + 3.0f * s * re.w)) * rate.x;
        const float rate_im = (im.y + s * (2.0f * im.z + 3.0f * s * im.w)) * rate.x;
        const float phase_rate = float(id.x) * rate.y + float(id.y) * rate.z + float(id.z) * rate.w;
        const float derivative_re = rate_re + phase_rate * amplitude_im;
        amplitude_im = rate_im - phase_rate * amplitude_re;
        amplitude_re = derivative_re;
      }

      if (id.w == PHASOR_RESTART) {
        float cos_phase;
        const float sin_phase = sincos(
            float(id.x) * point.y + float(id.y) * point.z + float(id.z) * point.w, cos_phase);
        pc = cos_phase;
        ps = -sin_phase;
      } else if (id.w != PHASOR_SAME) {
        const float2 step = (id.w == PHASOR_STEP1) ? er1 : er2;
        const float c = pc * step.x - ps * step.y;
        ps = pc * step.y + ps * step.x;
        pc = c;
      }

      // P = exp(-i phase) * amplitude
      const float a = pc * amplitude_re - ps * amplitude_im;
      const float b = pc * amplitude_im + ps * amplitude_re;
      part_re += a * y.x + b * y.z;
      part_im += a * y.y + b * y.w;
    }
    total_re = compensated_add(total_re, part_re);
    total_im = compensated_add(total_im, part_im);
  }
  waveform[sample] = float4(total_re.x, total_re.y, total_im.x, total_im.y);
}

kernel void few_td_sum_single(
    device float4 *waveform [[buffer(0)]],
    const device float4 *amp_re [[buffer(1)]],
    const device float4 *amp_im [[buffer(2)]],
    const device float4 *ylm [[buffer(3)]],
    const device int4 *mode_index [[buffer(4)]],
    const device uint *knots [[buffer(5)]],
    const device float4 *points [[buffer(6)]],
    constant SumParameters &parameters [[buffer(7)]],
    uint sample [[thread_position_in_grid]]) {
  td_sum_single(waveform, amp_re, amp_im, ylm, mode_index, knots, points, points, false,
                parameters, sample);
}

kernel void few_td_sum_single_derivative(
    device float4 *waveform [[buffer(0)]],
    const device float4 *amp_re [[buffer(1)]],
    const device float4 *amp_im [[buffer(2)]],
    const device float4 *ylm [[buffer(3)]],
    const device int4 *mode_index [[buffer(4)]],
    const device uint *knots [[buffer(5)]],
    const device float4 *points [[buffer(6)]],
    const device float4 *rates [[buffer(7)]],
    constant SumParameters &parameters [[buffer(8)]],
    uint sample [[thread_position_in_grid]]) {
  td_sum_single(waveform, amp_re, amp_im, ylm, mode_index, knots, points, rates, true,
                parameters, sample);
}

// ---------------------------------------------------------------------------------------------
// Double-single precision: a value is the unevaluated sum of a float2's components
// ---------------------------------------------------------------------------------------------

inline float2 ds_normalize(float high, float low) {
  const float sum = high + low;
  return float2(sum, low - (sum - high));
}

inline float2 ds_add(float2 left, float2 right) {
  const float sum = left.x + right.x;
  const float virtual_right = sum - left.x;
  const float error = (left.x - (sum - virtual_right)) +
                      (right.x - virtual_right) + left.y + right.y;
  return ds_normalize(sum, error);
}

inline float2 ds_negate(float2 value) {
  return float2(-value.x, -value.y);
}

inline float2 ds_subtract(float2 left, float2 right) {
  return ds_add(left, ds_negate(right));
}

inline float2 ds_multiply(float2 left, float2 right) {
  const float product = left.x * right.x;
  float error = fma(left.x, right.x, -product);
  error = fma(left.x, right.y, error);
  error = fma(left.y, right.x, error);
  error = fma(left.y, right.y, error);
  return ds_normalize(product, error);
}

inline float2 ds_multiply_float(float2 value, float factor) {
  const float product = value.x * factor;
  float error = fma(value.x, factor, -product);
  error = fma(value.y, factor, error);
  return ds_normalize(product, error);
}

inline float2 ds_polynomial_even(float2 x2, thread const float2 *coefficients,
                                 int highest_index) {
  float2 result = coefficients[highest_index];
  for (int index = highest_index - 1; index >= 0; --index) {
    result = ds_add(ds_multiply(result, x2), coefficients[index]);
  }
  return result;
}

inline void ds_sincos(float2 angle, thread float2 &sine, thread float2 &cosine) {
  constexpr float inverse_two_pi = 0.15915494309189535f;
  constexpr float2 two_pi = float2(6.283185482025146484375f, -1.7484555314695172e-7f);
  constexpr float2 pi = float2(3.1415927410125732421875f, -8.7422776573475858e-8f);
  constexpr float2 half_pi = float2(1.57079637050628662109375f, -4.3711388286737929e-8f);

  // The host reduces each base phase, so the combined mode angle is small and the quotient is
  // an exact integer in single precision for every mode index FEW supports.
  const float quotient = rint((angle.x + angle.y) * inverse_two_pi);
  float2 reduced = ds_subtract(angle, ds_multiply_float(two_pi, quotient));
  if (reduced.x > pi.x) {
    reduced = ds_subtract(reduced, two_pi);
  } else if (reduced.x < -pi.x) {
    reduced = ds_add(reduced, two_pi);
  }

  float cosine_sign = 1.0f;
  if (reduced.x > half_pi.x) {
    reduced = ds_subtract(pi, reduced);
    cosine_sign = -1.0f;
  } else if (reduced.x < -half_pi.x) {
    reduced = ds_subtract(ds_negate(pi), reduced);
    cosine_sign = -1.0f;
  }

  // Taylor coefficients, split from their double-precision values. On [-pi/2, pi/2] the first
  // omitted terms are below 5e-14.
  const float2 sine_coefficients[9] = {
      float2(1.0f, 0.0f),
      float2(-0.1666666716337204f, 4.9670538793122887e-9f),
      float2(0.008333333767950535f, -4.3461720333759502e-10f),
      float2(-0.00019841270113829523f, 2.7255968749334558e-12f),
      float2(2.7557318844628753e-6f, 3.7935712242972291e-14f),
      float2(-2.5052107943679403e-8f, -4.4176230446483665e-16f),
      float2(1.6059044372074283e-10f, -5.3525265115627256e-18f),
      float2(-7.6471636098127127e-13f, -1.2200710471178288e-20f),
      float2(2.8114573589663704e-15f, -1.0462084739763658e-22f)};
  const float2 cosine_coefficients[10] = {
      float2(1.0f, 0.0f),
      float2(-0.5f, 0.0f),
      float2(0.0416666679084301f, -1.2417634698280722e-9f),
      float2(-0.0013888889225199819f, 3.3631094437103215e-11f),
      float2(2.4801587642286904e-5f, -3.4069960936668198e-13f),
      float2(-2.755731998149713e-7f, 7.5751122090511949e-15f),
      float2(2.0876755879584152e-9f, 1.1082839809204342e-16f),
      float2(-1.147074536050896e-11f, -2.3722076892312381e-19f),
      float2(4.7794772561329454e-14f, 7.6254440444864298e-22f),
      float2(-1.5619206814541513e-16f, -1.5404471465941993e-24f)};

  const float2 x2 = ds_multiply(reduced, reduced);
  sine = ds_multiply(reduced, ds_polynomial_even(x2, sine_coefficients, 8));
  cosine = ds_multiply_float(ds_polynomial_even(x2, cosine_coefficients, 9), cosine_sign);
}

// c0 + s (c1 + s (c2 + s c3)) with the coefficients stored as float4s of high and low words
inline float2 ds_cubic(float4 high, float4 low, float2 s) {
  float2 result = float2(high.w, low.w);
  result = ds_add(ds_multiply(result, s), float2(high.z, low.z));
  result = ds_add(ds_multiply(result, s), float2(high.y, low.y));
  return ds_add(ds_multiply(result, s), float2(high.x, low.x));
}

// its derivative with respect to s: c1 + s (2 c2 + 3 s c3)
inline float2 ds_cubic_derivative(float4 high, float4 low, float2 s) {
  float2 result = ds_multiply_float(ds_multiply(float2(high.w, low.w), s), 3.0f);
  result = ds_add(result, ds_multiply_float(float2(high.z, low.z), 2.0f));
  return ds_add(ds_multiply(result, s), float2(high.y, low.y));
}

// The buffers are those of td_sum_single, each split into high and low words.
inline void td_sum_double(
    device float4 *waveform,
    const device float4 *amp_re_high,
    const device float4 *amp_re_low,
    const device float4 *amp_im_high,
    const device float4 *amp_im_low,
    const device float4 *ylm_high,
    const device float4 *ylm_low,
    const device int4 *mode_index,
    const device uint *knots,
    const device float4 *points_high,
    const device float4 *points_low,
    const device float4 *rates_high,
    const device float4 *rates_low,
    const bool derivative,
    constant SumParameters &parameters,
    uint sample) {
  if (sample >= parameters.sample_count) {
    return;
  }
  float4 rate_high = float4(0.0f);
  float4 rate_low = float4(0.0f);
  if (derivative) {
    rate_high = rates_high[sample];
    rate_low = rates_low[sample];
  }
  const float2 inverse_width = float2(rate_high.x, rate_low.x);
  const float2 rate_phi = float2(rate_high.y, rate_low.y);
  const float2 rate_theta = float2(rate_high.z, rate_low.z);
  const float2 rate_r = float2(rate_high.w, rate_low.w);
  const uint mode_count = parameters.mode_count;
  const uint offset = knots[sample] * mode_count;
  const float4 point_high = points_high[sample];
  const float4 point_low = points_low[sample];
  const float2 s = float2(point_high.x, point_low.x);
  const float2 phi_phi = float2(point_high.y, point_low.y);
  const float2 phi_theta = float2(point_high.z, point_low.z);
  const float2 phi_r = float2(point_high.w, point_low.w);

  // exp(-i Phi_r) and exp(-2i Phi_r), as (cos, -sin)
  float2 sin_r;
  float2 cos_r;
  ds_sincos(phi_r, sin_r, cos_r);
  const float2 er1_c = cos_r;
  const float2 er1_s = ds_negate(sin_r);
  const float2 er2_c = ds_subtract(ds_multiply(cos_r, cos_r), ds_multiply(sin_r, sin_r));
  const float2 er2_s = ds_multiply_float(ds_multiply(sin_r, cos_r), -2.0f);

  float2 pc = float2(1.0f, 0.0f);
  float2 ps = float2(0.0f, 0.0f);
  float2 total_re = float2(0.0f);
  float2 total_im = float2(0.0f);
  for (uint mode = 0; mode < mode_count; ++mode) {
    const int4 id = mode_index[mode];
    const float4 re_high = amp_re_high[offset + mode];
    const float4 re_low = amp_re_low[offset + mode];
    const float4 im_high = amp_im_high[offset + mode];
    const float4 im_low = amp_im_low[offset + mode];
    float2 amplitude_re = ds_cubic(re_high, re_low, s);
    float2 amplitude_im = ds_cubic(im_high, im_low, s);
    if (derivative) {
      // replace A by dA/dt - i A dPhi/dt
      const float2 rate_re = ds_multiply(ds_cubic_derivative(re_high, re_low, s), inverse_width);
      const float2 rate_im = ds_multiply(ds_cubic_derivative(im_high, im_low, s), inverse_width);
      float2 phase_rate = ds_multiply_float(rate_phi, float(id.x));
      phase_rate = ds_add(phase_rate, ds_multiply_float(rate_theta, float(id.y)));
      phase_rate = ds_add(phase_rate, ds_multiply_float(rate_r, float(id.z)));
      const float2 derivative_re = ds_add(rate_re, ds_multiply(phase_rate, amplitude_im));
      amplitude_im = ds_subtract(rate_im, ds_multiply(phase_rate, amplitude_re));
      amplitude_re = derivative_re;
    }

    if (id.w == PHASOR_RESTART) {
      float2 phase = ds_multiply_float(phi_phi, float(id.x));
      phase = ds_add(phase, ds_multiply_float(phi_theta, float(id.y)));
      phase = ds_add(phase, ds_multiply_float(phi_r, float(id.z)));
      float2 sin_phase;
      float2 cos_phase;
      ds_sincos(phase, sin_phase, cos_phase);
      pc = cos_phase;
      ps = ds_negate(sin_phase);
    } else if (id.w != PHASOR_SAME) {
      const float2 ec = (id.w == PHASOR_STEP1) ? er1_c : er2_c;
      const float2 es = (id.w == PHASOR_STEP1) ? er1_s : er2_s;
      const float2 c = ds_subtract(ds_multiply(pc, ec), ds_multiply(ps, es));
      ps = ds_add(ds_multiply(pc, es), ds_multiply(ps, ec));
      pc = c;
    }

    // P = exp(-i phase) * amplitude
    const float2 a = ds_subtract(ds_multiply(pc, amplitude_re), ds_multiply(ps, amplitude_im));
    const float2 b = ds_add(ds_multiply(pc, amplitude_im), ds_multiply(ps, amplitude_re));
    const float4 y_high = ylm_high[mode];
    const float4 y_low = ylm_low[mode];
    total_re = ds_add(total_re, ds_add(ds_multiply(a, float2(y_high.x, y_low.x)),
                                       ds_multiply(b, float2(y_high.z, y_low.z))));
    total_im = ds_add(total_im, ds_add(ds_multiply(a, float2(y_high.y, y_low.y)),
                                       ds_multiply(b, float2(y_high.w, y_low.w))));
  }
  waveform[sample] = float4(total_re.x, total_re.y, total_im.x, total_im.y);
}

kernel void few_td_sum_double(
    device float4 *waveform [[buffer(0)]],
    const device float4 *amp_re_high [[buffer(1)]],
    const device float4 *amp_re_low [[buffer(2)]],
    const device float4 *amp_im_high [[buffer(3)]],
    const device float4 *amp_im_low [[buffer(4)]],
    const device float4 *ylm_high [[buffer(5)]],
    const device float4 *ylm_low [[buffer(6)]],
    const device int4 *mode_index [[buffer(7)]],
    const device uint *knots [[buffer(8)]],
    const device float4 *points_high [[buffer(9)]],
    const device float4 *points_low [[buffer(10)]],
    constant SumParameters &parameters [[buffer(11)]],
    uint sample [[thread_position_in_grid]]) {
  td_sum_double(waveform, amp_re_high, amp_re_low, amp_im_high, amp_im_low, ylm_high, ylm_low,
                mode_index, knots, points_high, points_low, points_high, points_low, false,
                parameters, sample);
}

kernel void few_td_sum_double_derivative(
    device float4 *waveform [[buffer(0)]],
    const device float4 *amp_re_high [[buffer(1)]],
    const device float4 *amp_re_low [[buffer(2)]],
    const device float4 *amp_im_high [[buffer(3)]],
    const device float4 *amp_im_low [[buffer(4)]],
    const device float4 *ylm_high [[buffer(5)]],
    const device float4 *ylm_low [[buffer(6)]],
    const device int4 *mode_index [[buffer(7)]],
    const device uint *knots [[buffer(8)]],
    const device float4 *points_high [[buffer(9)]],
    const device float4 *points_low [[buffer(10)]],
    const device float4 *rates_high [[buffer(11)]],
    const device float4 *rates_low [[buffer(12)]],
    constant SumParameters &parameters [[buffer(13)]],
    uint sample [[thread_position_in_grid]]) {
  td_sum_double(waveform, amp_re_high, amp_re_low, amp_im_high, amp_im_low, ylm_high, ylm_low,
                mode_index, knots, points_high, points_low, rates_high, rates_low, true,
                parameters, sample);
}
)METAL";

void set_error(const std::string &message) {
  last_error = message.empty() ? "Metal summation failed without reporting a reason" : message;
}

void set_error(NSString *prefix, NSError *error) {
  NSString *description = error ? error.localizedDescription : @"unknown error";
  set_error(std::string(prefix.UTF8String) + ": " + description.UTF8String);
}

id<MTLBuffer> make_buffer(id<MTLDevice> device, std::size_t bytes) {
  bytes = std::max<std::size_t>(bytes, 4 * sizeof(float));
  if (bytes > device.maxBufferLength) {
    set_error("Metal summation buffer exceeds the device limit");
    return nil;
  }
  id<MTLBuffer> buffer = [device newBufferWithLength:static_cast<NSUInteger>(bytes)
                                             options:MTLResourceStorageModeShared];
  if (!buffer) {
    set_error("Metal failed to allocate a summation buffer");
  }
  return buffer;
}

// Single and double-single values share float32's exponent range: anything non-finite or beyond
// FLT_MAX would silently become inf/NaN.
inline bool representable(double value) {
  return std::isfinite(value) &&
         std::abs(value) <= static_cast<double>(std::numeric_limits<float>::max());
}

inline void split_value(double value, float *high, float *low) {
  *high = static_cast<float>(value);
  *low = static_cast<float>(value - static_cast<double>(*high));
}

// Store four doubles as a float4 (single precision) or as float4s of high and low words.
inline bool store_quad(const double values[4], float *high, float *low) {
  bool valid = true;
  for (int index = 0; index < 4; ++index) {
    valid = valid && representable(values[index]);
    if (low) {
      split_value(values[index], high + index, low + index);
    } else {
      high[index] = static_cast<float>(values[index]);
    }
  }
  return valid;
}

// derivative of eval_phase (below) with respect to s
inline double eval_phase_derivative(const double *c, double s) {
  const double s2 = s * s, s3 = s2 * s, s4 = s3 * s, s5 = s4 * s, s6 = s5 * s;
  return c[1] + c[2] * (1. - 2. * s) + c[3] * (2. * s - 3. * s2) + c[4] * (2. * s - 6. * s2 + 4. * s3) +
         c[5] * (3. * s2 - 8. * s3 + 5. * s4) + c[6] * (3. * s2 - 12. * s3 + 15. * s4 - 6. * s5) +
         c[7] * (4. * s3 - 15. * s4 + 18. * s5 - 7. * s6);
}

// Store `count` doubles as component `component` of consecutive float4s: in single precision, or
// (with `low`) as high and low words.
inline void store_component(const double *values, std::size_t count, float *high, float *low, int component) {
  if (low) {
    for (std::size_t q = 0; q < count; ++q) {
      const float h = static_cast<float>(values[q]);
      high[4 * q + component] = h;
      low[4 * q + component] = static_cast<float>(values[q] - static_cast<double>(h));
    }
  } else {
    for (std::size_t q = 0; q < count; ++q) {
      high[4 * q + component] = static_cast<float>(values[q]);
    }
  }
}

// 8-coefficient phase spline of one knot interval, in the normalised coordinate s (s1 = 1 - s)
inline double eval_phase(const double *c, double s, double s1) {
  return c[0] + s * (c[1] + s1 * (c[2] + s * (c[3] + s1 * (c[4] + s * (c[5] + s1 * (c[6] + s * c[7]))))));
}

// phase modulo 2 pi, in [-pi, pi]. The fused multiply-add is essential: k * 2 pi must not be
// rounded before the subtraction.
inline double reduce_2pi(double phase) {
  const double k = std::rint(phase * 0.15915494309189533577);
  return std::fma(-k, 6.28318530717958623200, phase) - k * 2.44929359829470635445e-16;
}

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *name) {
  id<MTLFunction> function = [library newFunctionWithName:name];
  if (!function) {
    set_error("Metal summation function was not found in the compiled library");
    return nil;
  }
  NSError *error = nil;
  id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
  if (!pipeline) {
    set_error(@"Metal summation pipeline creation failed", error);
  }
  return pipeline;
}

} // namespace

extern "C" {

const char *few_metal_sum_last_error() {
  return last_error.empty() ? "Metal summation failed without reporting a reason" : last_error.c_str();
}

void *few_metal_sum_context_create() {
  @autoreleasepool {
    last_error.clear();
    auto *context = new (std::nothrow) SumContext();
    if (!context) {
      set_error("Failed to allocate Metal summation context");
      return nullptr;
    }
    context->device = MTLCreateSystemDefaultDevice();
    context->queue = [context->device newCommandQueue];
    if (!context->device || !context->queue) {
      set_error("Metal device or summation queue is unavailable");
      delete context;
      return nullptr;
    }
    // The compensated and double-single arithmetic relies on the operations being evaluated
    // exactly as written, so fast-math optimisations must be off.
    MTLCompileOptions *options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
      options.mathMode = MTLMathModeSafe;
      options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError *error = nil;
    id<MTLLibrary> library = [context->device newLibraryWithSource:[NSString stringWithUTF8String:metal_source]
                                                           options:options
                                                             error:&error];
    if (!library) {
      set_error(@"Metal summation runtime compilation failed", error);
      delete context;
      return nullptr;
    }
    NSString *const names[2][2] = {{@"few_td_sum_double", @"few_td_sum_single"},
                                   {@"few_td_sum_double_derivative", @"few_td_sum_single_derivative"}};
    for (int derivative = 0; derivative < 2; ++derivative) {
      for (int single = 0; single < 2; ++single) {
        context->pipelines[derivative][single] = make_pipeline(context->device, library, names[derivative][single]);
        if (!context->pipelines[derivative][single]) {
          delete context;
          return nullptr;
        }
      }
    }
    return context;
  }
}

void few_metal_sum_context_destroy(void *opaque_context) {
  @autoreleasepool {
    delete static_cast<SumContext *>(opaque_context);
  }
}

int few_metal_sum_evaluate(void *opaque_context, double *waveform, const double *t_knots, const double *interp_array,
                           const double *phase_interp_array, const double *ylms, const int *mode_inds,
                           const int *dense_knot_bounds, int n_knots, int num_modes, int n_out,
                           int use_custom_t_grid, const double *custom_t_grid, double t0, double delta_t,
                           int single_precision, int time_derivative, double *gpu_seconds) {
  @autoreleasepool {
    last_error.clear();
    if (gpu_seconds) {
      *gpu_seconds = 0.0;
    }
    if (!opaque_context || !waveform || !t_knots || !interp_array || !phase_interp_array || !ylms || !mode_inds ||
        !dense_knot_bounds || (use_custom_t_grid && !custom_t_grid) || n_knots < 2 || num_modes < 1 || n_out < 1) {
      set_error("Invalid Metal summation arguments");
      return -1;
    }
    auto *context = static_cast<SumContext *>(opaque_context);
    const bool single = single_precision != 0;
    const bool derivative = time_derivative != 0;
    const std::size_t n_intervals = static_cast<std::size_t>(n_knots) - 1;
    const std::size_t modes = static_cast<std::size_t>(num_modes);
    const std::size_t quad = 4 * sizeof(float);

    // ---- knot intervals: the samples of interval k are [bounds[k], bounds[k + 1]) ----
    for (int knot = 0; knot < n_knots; ++knot) {
      if (dense_knot_bounds[knot] < 0 || dense_knot_bounds[knot] > n_out ||
          (knot && dense_knot_bounds[knot] < dense_knot_bounds[knot - 1])) {
        set_error("Metal summation: the knot interval bounds must be non-decreasing and within the output");
        return -1;
      }
      if (knot + 1 < n_knots && dense_knot_bounds[knot + 1] > dense_knot_bounds[knot]) {
        const double width = t_knots[knot + 1] - t_knots[knot];
        if (!std::isfinite(width) || width == 0.0) {
          set_error("Metal summation requires finite, distinct time knots");
          return -1;
        }
      }
    }
    const std::size_t first_sample = static_cast<std::size_t>(dense_knot_bounds[0]);
    const std::size_t end_sample = static_cast<std::size_t>(dense_knot_bounds[n_knots - 1]);
    if (end_sample <= first_sample) {
      return 0; // no samples within the trajectory
    }
    // the shaders index the per-knot tables with 32-bit unsigned integers
    if (n_intervals > std::numeric_limits<std::uint32_t>::max() / modes) {
      set_error("Metal summation: the amplitude spline exceeds the 32-bit shader index range");
      return -1;
    }

    // ---- per-mode and per-(knot, mode) tables ----
    const std::size_t table_bytes = n_intervals * modes * quad;
    id<MTLBuffer> amp_re_high = make_buffer(context->device, table_bytes);
    id<MTLBuffer> amp_im_high = make_buffer(context->device, table_bytes);
    id<MTLBuffer> amp_re_low = single ? nil : make_buffer(context->device, table_bytes);
    id<MTLBuffer> amp_im_low = single ? nil : make_buffer(context->device, table_bytes);
    id<MTLBuffer> ylm_high = make_buffer(context->device, modes * quad);
    id<MTLBuffer> ylm_low = single ? nil : make_buffer(context->device, modes * quad);
    id<MTLBuffer> index_buffer = make_buffer(context->device, modes * 4 * sizeof(std::int32_t));
    if (!amp_re_high || !amp_im_high || !ylm_high || !index_buffer ||
        (!single && (!amp_re_low || !amp_im_low || !ylm_low))) {
      return -1;
    }

    const int *l_values = mode_inds;
    const int *m_values = mode_inds + modes;
    const int *k_values = mode_inds + 2 * modes;
    const int *n_values = mode_inds + 3 * modes;
    {
      auto *index = static_cast<std::int32_t *>(index_buffer.contents);
      auto *y_high = static_cast<float *>(ylm_high.contents);
      auto *y_low = single ? nullptr : static_cast<float *>(ylm_low.contents);
      bool valid = true;
      for (std::size_t g = 0; g < modes; ++g) {
        const double yp_re = ylms[2 * g];
        const double yp_im = ylms[2 * g + 1];
        double ym_re = 0.0;
        double ym_im = 0.0;
        if (m_values[g] != 0) {
          // minus-m harmonic with the conjugate mode symmetry factor; m = 0 has no conjugate term
          const double sign = ((l_values[g] + k_values[g]) & 1) ? -1.0 : 1.0;
          ym_re = sign * ylms[2 * (modes + g)];
          ym_im = sign * ylms[2 * (modes + g) + 1];
        }
        const double y[4] = {yp_re + ym_re, yp_im + ym_im, -(yp_im - ym_im), yp_re - ym_re};
        valid = store_quad(y, y_high + 4 * g, y_low ? y_low + 4 * g : nullptr) && valid;

        int update = kPhasorRestart;
        if (g > 0 && m_values[g - 1] == m_values[g] && k_values[g - 1] == k_values[g]) {
          const long long dn = static_cast<long long>(n_values[g]) - n_values[g - 1];
          if (dn >= 0 && dn <= 2) {
            update = (dn == 0) ? kPhasorSame : static_cast<int>(dn);
          }
        }
        index[4 * g] = m_values[g];
        index[4 * g + 1] = k_values[g];
        index[4 * g + 2] = n_values[g];
        index[4 * g + 3] = update;
      }
      if (!valid) {
        set_error("Metal summation: the spin-weighted spherical harmonics contain a non-finite value or one "
                  "outside the float32 range");
        return -1;
      }
    }

    {
      // The amplitude splines are cubics in x = t - t_knots[knot] = s * width. Scaling the
      // coefficients by powers of the width (in double) keeps them comparable to the amplitude.
      auto *re_high = static_cast<float *>(amp_re_high.contents);
      auto *im_high = static_cast<float *>(amp_im_high.contents);
      auto *re_low = single ? nullptr : static_cast<float *>(amp_re_low.contents);
      auto *im_low = single ? nullptr : static_cast<float *>(amp_im_low.contents);
      const std::size_t per_knot = 2 * modes;
      const std::size_t num_base = static_cast<std::size_t>(n_knots) * per_knot;
      std::atomic<bool> valid_flag{true};
      std::atomic<bool> *valid = &valid_flag;
      dispatch_apply(n_intervals, DISPATCH_APPLY_AUTO, ^(std::size_t knot) {
        // intervals without samples are never read by the kernels
        const bool used = dense_knot_bounds[knot + 1] > dense_knot_bounds[knot];
        const double width = used ? t_knots[knot + 1] - t_knots[knot] : 0.0;
        const double scale[4] = {used ? 1.0 : 0.0, width, width * width, width * width * width};
        bool knot_valid = true;
        for (std::size_t g = 0; g < modes; ++g) {
          const std::size_t ind_re = knot * per_knot + g;
          const std::size_t ind_im = ind_re + modes;
          double re[4] = {0.0, 0.0, 0.0, 0.0};
          double im[4] = {0.0, 0.0, 0.0, 0.0};
          if (used) {
            for (int power = 0; power < 4; ++power) {
              re[power] = interp_array[power * num_base + ind_re] * scale[power];
              im[power] = interp_array[power * num_base + ind_im] * scale[power];
            }
          }
          const std::size_t position = 4 * (knot * modes + g);
          knot_valid = store_quad(re, re_high + position, re_low ? re_low + position : nullptr) && knot_valid;
          knot_valid = store_quad(im, im_high + position, im_low ? im_low + position : nullptr) && knot_valid;
        }
        if (!knot_valid) {
          valid->store(false);
        }
      });
      if (!valid_flag.load()) {
        set_error("Metal summation: the amplitude spline contains a non-finite value or one outside the float32 "
                  "range");
        return -1;
      }
    }

    // ---- lanes and batches of output samples ----
    const std::size_t total_samples = end_sample - first_sample;
    const std::size_t lanes = std::clamp<std::size_t>(
        total_samples / kMinLaneSamples, 1,
        std::min<std::size_t>(kMaxLanes, NSProcessInfo.processInfo.activeProcessorCount));
    const std::size_t lane_samples = (total_samples + lanes - 1) / lanes;
    const double batch_evaluations = single ? kSingleBatchEvaluations : kDoubleBatchEvaluations;
    const std::size_t batch_capacity = std::min(
        lane_samples,
        std::clamp(static_cast<std::size_t>(batch_evaluations / static_cast<double>(modes)), kMinBatchSamples,
                   kMaxBatchSamples));

    id<MTLComputePipelineState> pipeline = context->pipelines[derivative ? 1 : 0][single ? 1 : 0];
    const NSUInteger width = std::max<NSUInteger>(pipeline.threadExecutionWidth, 1);
    const NSUInteger desired = std::min<NSUInteger>(256, pipeline.maxTotalThreadsPerThreadgroup);
    const NSUInteger group_threads = std::max<NSUInteger>(width, desired - desired % width);
    const std::size_t phase_stride = 3 * static_cast<std::size_t>(n_knots);

    // state shared between the lanes: the first error, and when each batch ran on the GPU
    std::mutex shared_mutex;
    std::string shared_error;
    std::vector<std::pair<double, double>> gpu_intervals;
    const auto fail = [&](const std::string &message) -> bool {
      std::lock_guard<std::mutex> lock(shared_mutex);
      if (shared_error.empty()) {
        shared_error = message;
      }
      return false;
    };

    // wait for the batch of a set to finish on the GPU and add its result to the waveform
    const auto finish = [&](SampleSet &set) -> bool {
      id<MTLCommandBuffer> command_buffer = set.pending;
      set.pending = nil;
      [command_buffer waitUntilCompleted];
      if (command_buffer.status != MTLCommandBufferStatusCompleted) {
        NSString *description = command_buffer.error ? command_buffer.error.localizedDescription : @"unknown error";
        return fail(std::string("Metal summation command failed: ") + description.UTF8String);
      }
      const double gpu_start = command_buffer.GPUStartTime;
      const double gpu_end = command_buffer.GPUEndTime;
      if (gpu_end >= gpu_start && gpu_start > 0.0) {
        std::lock_guard<std::mutex> lock(shared_mutex);
        gpu_intervals.emplace_back(gpu_start, gpu_end);
      }
      const auto *parts = static_cast<const float *>(set.output.contents);
      double *destination = waveform + 2 * set.start;
      for (std::size_t j = 0; j < set.count; ++j) {
        destination[2 * j] += static_cast<double>(parts[4 * j]) + static_cast<double>(parts[4 * j + 1]);
        destination[2 * j + 1] += static_cast<double>(parts[4 * j + 2]) + static_cast<double>(parts[4 * j + 3]);
      }
      return true;
    };

    // sum the samples [lane_first, lane_end)
    const auto run_lane = [&](std::size_t lane_first, std::size_t lane_end) -> bool {
      SampleSet sets[kPipelineDepth];
      std::size_t batch_index = 0;
      for (std::size_t batch_start = lane_first; batch_start < lane_end; batch_start += batch_capacity, ++batch_index) {
        const std::size_t batch_samples = std::min(batch_capacity, lane_end - batch_start);
        SampleSet &set = sets[batch_index % kPipelineDepth];
        if (set.pending && !finish(set)) {
          return false;
        }
        if (!set.output) {
          set.output = make_buffer(context->device, batch_capacity * quad);
          set.knots = make_buffer(context->device, batch_capacity * sizeof(std::uint32_t));
          set.points_high = make_buffer(context->device, batch_capacity * quad);
          set.points_low = single ? nil : make_buffer(context->device, batch_capacity * quad);
          set.rates_high = derivative ? make_buffer(context->device, batch_capacity * quad) : nil;
          set.rates_low = derivative && !single ? make_buffer(context->device, batch_capacity * quad) : nil;
          if (!set.output || !set.knots || !set.points_high || (!single && !set.points_low) ||
              (derivative && !set.rates_high) || (derivative && !single && !set.rates_low)) {
            return fail("Metal failed to allocate a summation buffer");
          }
        }
        auto *sample_knots = static_cast<std::uint32_t *>(set.knots.contents);
        auto *point_high = static_cast<float *>(set.points_high.contents);
        auto *point_low = single ? nullptr : static_cast<float *>(set.points_low.contents);
        auto *rate_high = derivative ? static_cast<float *>(set.rates_high.contents) : nullptr;
        auto *rate_low = derivative && !single ? static_cast<float *>(set.rates_low.contents) : nullptr;

        // Per-sample knot interval, normalised knot coordinate and reduced base phases.
        {
          const std::size_t begin = 0;
          const std::size_t end = batch_samples;
          // last interval starting at or before the first sample of the batch: this skips empty
          // intervals, and is at most n_knots - 2 as every sample precedes the final bound
          std::size_t knot = static_cast<std::size_t>(
              std::upper_bound(dense_knot_bounds, dense_knot_bounds + n_knots, static_cast<int>(batch_start + begin)) -
              dense_knot_bounds) - 1;
          // Each run of samples within one knot interval is handled in chunks, as a sequence of
          // simple loops over small arrays that the compiler can vectorise.
          double phase_coeffs[24];
          double s_values[kHostChunk];
          double values[kHostChunk];
          std::size_t j = begin;
          while (j < end) {
            const std::size_t i = batch_start + j;
            while (knot + 1 < n_intervals && static_cast<std::size_t>(dense_knot_bounds[knot + 1]) <= i) {
              ++knot;
            }
            for (int which = 0; which < 24; ++which) {
              phase_coeffs[which] = phase_interp_array[(which & 7) * phase_stride + knot * 3 + (which >> 3)];
            }
            const double start_t = t_knots[knot];
            const double width = t_knots[knot + 1] - start_t;
            std::size_t run_end = std::min(end, j + kHostChunk);
            if (knot + 1 < n_intervals) {
              run_end = std::min(run_end, static_cast<std::size_t>(dense_knot_bounds[knot + 1]) - batch_start);
            }
            const std::size_t count = run_end - j;

            // normalised knot coordinate. Divide, as interpolate.cu does: the phases change by
            // ~1e5 rad over an interval, so a rounding difference in s would show up at the 1e-10
            // level.
            if (use_custom_t_grid) {
              for (std::size_t q = 0; q < count; ++q) {
                s_values[q] = (custom_t_grid[i + q] - start_t) / width;
              }
            } else {
              for (std::size_t q = 0; q < count; ++q) {
                s_values[q] = (t0 + delta_t * static_cast<double>(i + q) - start_t) / width;
              }
            }
            const std::uint32_t knot_index = static_cast<std::uint32_t>(knot);
            for (std::size_t q = 0; q < count; ++q) {
              sample_knots[j + q] = knot_index;
            }
            store_component(s_values, count, point_high + 4 * j, point_low ? point_low + 4 * j : nullptr, 0);
            for (int phase = 0; phase < 3; ++phase) {
              const double *c = phase_coeffs + 8 * phase;
              for (std::size_t q = 0; q < count; ++q) {
                const double s = s_values[q];
                values[q] = reduce_2pi(eval_phase(c, s, 1.0 - s));
              }
              store_component(values, count, point_high + 4 * j, point_low ? point_low + 4 * j : nullptr, phase + 1);
            }
            if (rate_high) {
              // 1 / width converts d/ds to d/dt
              const double inverse_width = 1.0 / width;
              for (std::size_t q = 0; q < count; ++q) {
                values[q] = inverse_width;
              }
              store_component(values, count, rate_high + 4 * j, rate_low ? rate_low + 4 * j : nullptr, 0);
              for (int phase = 0; phase < 3; ++phase) {
                const double *c = phase_coeffs + 8 * phase;
                for (std::size_t q = 0; q < count; ++q) {
                  values[q] = eval_phase_derivative(c, s_values[q]) * inverse_width;
                }
                store_component(values, count, rate_high + 4 * j, rate_low ? rate_low + 4 * j : nullptr, phase + 1);
              }
            }
            j = run_end;
          }
        }

        SumParameters parameters{static_cast<std::uint32_t>(batch_samples), static_cast<std::uint32_t>(modes), {0, 0}};
        id<MTLCommandBuffer> command_buffer = [context->queue commandBuffer];
        if (!command_buffer) {
          return fail("Metal failed to allocate a summation command buffer");
        }
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (!encoder) {
          return fail("Metal failed to allocate a summation command encoder");
        }
        [encoder setComputePipelineState:pipeline];
        NSUInteger slot = 0;
        [encoder setBuffer:set.output offset:0 atIndex:slot++];
        [encoder setBuffer:amp_re_high offset:0 atIndex:slot++];
        if (!single) {
          [encoder setBuffer:amp_re_low offset:0 atIndex:slot++];
        }
        [encoder setBuffer:amp_im_high offset:0 atIndex:slot++];
        if (!single) {
          [encoder setBuffer:amp_im_low offset:0 atIndex:slot++];
        }
        [encoder setBuffer:ylm_high offset:0 atIndex:slot++];
        if (!single) {
          [encoder setBuffer:ylm_low offset:0 atIndex:slot++];
        }
        [encoder setBuffer:index_buffer offset:0 atIndex:slot++];
        [encoder setBuffer:set.knots offset:0 atIndex:slot++];
        [encoder setBuffer:set.points_high offset:0 atIndex:slot++];
        if (!single) {
          [encoder setBuffer:set.points_low offset:0 atIndex:slot++];
        }
        if (derivative) {
          [encoder setBuffer:set.rates_high offset:0 atIndex:slot++];
          if (!single) {
            [encoder setBuffer:set.rates_low offset:0 atIndex:slot++];
          }
        }
        [encoder setBytes:&parameters length:sizeof(parameters) atIndex:slot];
        [encoder dispatchThreads:MTLSizeMake(batch_samples, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(group_threads, 1, 1)];
        [encoder endEncoding];
        [command_buffer commit];
        set.pending = command_buffer;
        set.start = batch_start;
        set.count = batch_samples;
      }
      // the remaining batches, oldest first
      for (std::size_t offset = 0; offset < kPipelineDepth; ++offset) {
        SampleSet &set = sets[(batch_index + offset) % kPipelineDepth];
        if (set.pending && !finish(set)) {
          return false;
        }
      }
      return true;
    };

    if (lanes == 1) {
      run_lane(first_sample, end_sample);
    } else {
      const auto *lane = &run_lane;
      dispatch_apply(lanes, DISPATCH_APPLY_AUTO, ^(std::size_t index) {
        const std::size_t lane_first = first_sample + index * lane_samples;
        if (lane_first < end_sample) {
          (*lane)(lane_first, std::min(end_sample, lane_first + lane_samples));
        }
      });
    }
    if (!shared_error.empty()) {
      set_error(shared_error);
      return -1;
    }

    // GPU execution time: the union of the times at which the batches ran
    std::sort(gpu_intervals.begin(), gpu_intervals.end());
    double gpu_time = 0.0;
    double covered_until = 0.0;
    for (const auto &interval : gpu_intervals) {
      gpu_time += std::max(0.0, interval.second - std::max(interval.first, covered_until));
      covered_until = std::max(covered_until, interval.second);
    }
    if (gpu_seconds) {
      *gpu_seconds = gpu_time;
    }
    return 0;
  }
}

} // extern "C"
