#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <cstdint>
#include <limits>
#include <ATen/core/Tensor.h>
#include <ATen/AccumulateType.h>
#include <ATen/ceil_div.h>
#include <ATen/Dispatch.h>
#include <ATen/TensorUtils.h>
#include <ATen/Utils.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/UpSample.cuh>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <ATen/native/cuda/KernelUtils.cuh>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <c10/util/irange.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty.h>
#include <ATen/ops/upsample_bicubic2d_native.h>
#include <ATen/ops/upsample_bicubic2d_backward_native.h>
#endif

namespace at::native {
namespace {

#ifndef USE_ROCM
// Scale along one axis together with its reciprocal. Inverting the source
// position needs the reciprocal, and passing it in avoids a float division per
// input pixel, which otherwise dominates when the per-pixel work is small.
template <typename accscalar_t>
struct CubicScale {
  accscalar_t scale;
  accscalar_t inv_scale;
};

// Helper function to compute the output pixel range that can contribute to an
// input pixel. A cubic output taps input positions floor(src) - 1 .. floor(src) + 2,
// so input `p` can be reached when floor(src) is in [p - 2, p + 1].
template <typename accscalar_t>
__device__ __forceinline__ void compute_output_range_cubic(
    const int input_pos,
    const CubicScale<accscalar_t> scale,
    const int output_size,
    const bool align_corners,
    int& min_output,
    int& max_output) {
  if (scale.scale == static_cast<accscalar_t>(0)) {
    min_output = 0;
    max_output = output_size - 1;
    return;
  }

  accscalar_t lo, hi;
  if (align_corners) {
    lo = (static_cast<accscalar_t>(input_pos) - 2) * scale.inv_scale;
    hi = (static_cast<accscalar_t>(input_pos) + 2) * scale.inv_scale;
  } else {
    // Invert src = scale * (out + 0.5) - 0.5 over src in [input_pos - 2, input_pos + 2).
    lo = (static_cast<accscalar_t>(input_pos) - static_cast<accscalar_t>(1.5)) *
            scale.inv_scale -
        static_cast<accscalar_t>(0.5);
    hi = (static_cast<accscalar_t>(input_pos) + static_cast<accscalar_t>(2.5)) *
            scale.inv_scale -
        static_cast<accscalar_t>(0.5);
  }
  // The inverse bounds are rounded in accscalar_t and their magnitude is not
  // bounded by the sizes, so clamp them before narrowing to int.
  const int min_output_bound = lo < static_cast<accscalar_t>(1)
      ? 1
      : static_cast<int>(std::min(
            static_cast<int64_t>(std::ceil(lo)),
            static_cast<int64_t>(output_size)));
  const int max_output_bound = hi < static_cast<accscalar_t>(0)
      ? -1
      : static_cast<int>(std::min(
            static_cast<int64_t>(std::floor(hi)),
            static_cast<int64_t>(output_size - 1)));
  // The bounds above are rounded in accscalar_t. Include extra outputs on each
  // side and filter by exact interpolation participation below.
  min_output = min_output_bound > 0 ? min_output_bound - 1 : 0;
  max_output = max_output_bound < output_size - 1 ? max_output_bound + 1 : output_size - 1;
}

// The bounds above overshoot by at least one output per side; step them in so a
// single tap per output is enumerated without extra iterations. Callers still
// filter each visit, so an untrimmed bound only costs work, never correctness.
template <typename accscalar_t>
__device__ __forceinline__ void trim_output_range_cubic(
    const int input_pos,
    const accscalar_t scale,
    const bool align_corners,
    int& min_output,
    int& max_output) {
  const accscalar_t lo = static_cast<accscalar_t>(input_pos - 2);
  const accscalar_t hi = static_cast<accscalar_t>(input_pos + 2);
  if (min_output <= max_output &&
      area_pixel_compute_source_index<accscalar_t>(
          scale, min_output, align_corners, /*cubic=*/true) < lo) {
    ++min_output;
  }
  if (min_output <= max_output &&
      area_pixel_compute_source_index<accscalar_t>(
          scale, max_output, align_corners, /*cubic=*/true) >= hi) {
    --max_output;
  }
}

// The cubic taps of an output pixel whose source position is `src` read inputs
// at distance |j - 1 - (src - floor(src))| for j in [0, 4), i.e. at the distance
// between the input and the source position. Away from the borders exactly one
// tap lands on a given input, so its weight follows from that distance alone.
template <typename accscalar_t>
__device__ __forceinline__ accscalar_t cubic_weight(const accscalar_t dist) {
  const accscalar_t A = -0.75;
  if (dist <= static_cast<accscalar_t>(1)) {
    return cubic_convolution1<accscalar_t>(dist, A);
  }
  return cubic_convolution2<accscalar_t>(dist, A);
}

// The tap index (0..3) that input `input_pos` holds for an output whose source
// position is `src`, or -1 when the input is not a tap of that output. The
// membership is decided on integers: for large sizes fp32 cannot distinguish
// neighbouring inputs, so a distance computed from the rounded coordinate is
// wrong (it can reach the convolution's second branch with dist 4 and yield a
// nonzero weight for an input that is not a tap at all).
template <typename accscalar_t>
__device__ __forceinline__ int cubic_input_tap(
    const accscalar_t src,
    const int input_pos) {
  const accscalar_t floored = std::floor(src);
  const int64_t base = static_cast<int64_t>(floored);
  const int64_t tap = static_cast<int64_t>(input_pos) - base + 1;
  if (tap < 0 || tap >= 4) {
    return -1;
  }
  return static_cast<int>(tap);
}

// The interpolation weight of tap `tap` for a source position with the given
// fractional part, matching get_cubic_upsampling_coefficients.
template <typename accscalar_t>
__device__ __forceinline__ accscalar_t cubic_tap_coefficient(
    const accscalar_t t,
    const int tap) {
  const accscalar_t A = -0.75;
  switch (tap) {
    case 0: return cubic_convolution2<accscalar_t>(t + 1, A);
    case 1: return cubic_convolution1<accscalar_t>(t, A);
    case 2: return cubic_convolution1<accscalar_t>(1 - t, A);
    default: return cubic_convolution2<accscalar_t>(2 - t, A);
  }
}

// Geometry shared by the gather kernels. The gather runs on the channels-last
// layout, where the channels of a pixel are contiguous, so `vec_size` of them
// load and store as one vector and their interpolation weight is computed once.
template <typename accscalar_t>
struct CubicGeometry {
  int height1;
  int width1;
  int height2;
  int width2;
  int channels;
  CubicScale<accscalar_t> h_scale;
  CubicScale<accscalar_t> w_scale;
  bool align_corners;
};

// Accumulates the `vec_size` channels held at `src` into `acc`, scaled by the
// interpolation weight of the tap, which the channels share.
template <typename scalar_t, typename accscalar_t, int vec_size>
__device__ __forceinline__ void accumulate_channel_vector(
    accscalar_t (&acc)[vec_size],
    const scalar_t* __restrict__ src,
    const accscalar_t weight) {
  using vector_t = memory::aligned_vector<scalar_t, vec_size>;
  const vector_t value = *reinterpret_cast<const vector_t*>(src);
#pragma unroll
  for (int lane = 0; lane < vec_size; ++lane) {
    acc[lane] += weight * static_cast<accscalar_t>(value.val[lane]);
  }
}

// Stores the `vec_size` channels held in `acc` to `dst` as one vector.
template <typename scalar_t, typename accscalar_t, int vec_size>
__device__ __forceinline__ void store_channel_vector(
    scalar_t* __restrict__ dst,
    const accscalar_t (&acc)[vec_size]) {
  using vector_t = memory::aligned_vector<scalar_t, vec_size>;
  vector_t value;
#pragma unroll
  for (int lane = 0; lane < vec_size; ++lane) {
    value.val[lane] = static_cast<scalar_t>(acc[lane]);
  }
  *reinterpret_cast<vector_t*>(dst) = value;
}

// Number of input columns one thread gathers. The taps of neighbouring columns
// overlap, so a group of them shares an output window: the row weight is
// computed once for the group and each output row/column is loaded once and
// accumulated into every column of the group that reads it, instead of once per
// column. The halo of the group is the part of the shared window that only some
// of its columns read.
constexpr int kGatherTileW = 4;

// Interior group of `tile_w` consecutive input columns in one row. Only the
// columns that are interior may use this: the clamped taps of a border column
// need the tap enumeration.
template <typename scalar_t, typename accscalar_t, typename index_t, int vec_size, int tile_w>
__device__ __forceinline__ void cubic_gather_group_inner_nhwc(
    const index_t n,
    const int h1,
    const int w1,
    const int c,
    const CubicGeometry<accscalar_t>& g,
    const scalar_t* __restrict__ odata,
    accscalar_t (&acc)[tile_w][vec_size]) {
  int h2_min, h2_max, w2_min, w2_max, last_w2_min, last_w2_max;
  compute_output_range_cubic<accscalar_t>(
      h1, g.h_scale, g.height2, g.align_corners, h2_min, h2_max);
  compute_output_range_cubic<accscalar_t>(
      w1, g.w_scale, g.width2, g.align_corners, w2_min, w2_max);
  compute_output_range_cubic<accscalar_t>(
      w1 + tile_w - 1, g.w_scale, g.width2, g.align_corners, last_w2_min, last_w2_max);
  // The source position grows with the input column, so the window of the group
  // spans from the first column's window to the last column's.
  w2_min = min(w2_min, last_w2_min);
  w2_max = max(w2_max, last_w2_max);

  const accscalar_t h_lo = static_cast<accscalar_t>(h1 - 2);
  const accscalar_t h_hi = static_cast<accscalar_t>(h1 + 2);
  for (int h2 = h2_min; h2 <= h2_max; h2++) {
    const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
        g.h_scale.scale, h2, g.align_corners, /*cubic=*/true);
    if (h1r < h_lo || h1r >= h_hi) {
      continue;
    }
    const accscalar_t y_coeff =
        cubic_weight<accscalar_t>(fabs(h1r - static_cast<accscalar_t>(h1)));
    const scalar_t* orow =
        odata + idx_cl<index_t>(n, h2, w2_min, c, g.height2, g.width2, g.channels);
    for (int w2 = w2_min; w2 <= w2_max; w2++, orow += g.channels) {
      const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
          g.w_scale.scale, w2, g.align_corners, /*cubic=*/true);
#pragma unroll
      for (int k = 0; k < tile_w; k++) {
        const int tap = cubic_input_tap<accscalar_t>(w1r, w1 + k);
        if (tap < 0) {
          continue;
        }
        const accscalar_t x_coeff = cubic_tap_coefficient<accscalar_t>(
            w1r - std::floor(w1r), tap);
        accumulate_channel_vector<scalar_t, accscalar_t, vec_size>(
            acc[k], orow, y_coeff * x_coeff);
      }
    }
  }
}

// Interior input pixel: gathered by a single tap per axis, at the distance
// between the source position and the pixel, which is the common case and much
// cheaper than enumerating the four taps. Only usable when input coordinates
// are exactly representable in accscalar_t; large sizes take the border path.
template <typename scalar_t, typename accscalar_t, typename index_t, int vec_size>
__device__ __forceinline__ void cubic_gather_inner_nhwc(
    const index_t n,
    const int h1,
    const int w1,
    const int c,
    const CubicGeometry<accscalar_t>& g,
    const scalar_t* __restrict__ odata,
    accscalar_t (&acc)[vec_size]) {
  int h2_min, h2_max, w2_min, w2_max;
  compute_output_range_cubic<accscalar_t>(
      h1, g.h_scale, g.height2, g.align_corners, h2_min, h2_max);
  compute_output_range_cubic<accscalar_t>(
      w1, g.w_scale, g.width2, g.align_corners, w2_min, w2_max);
  trim_output_range_cubic<accscalar_t>(
      h1, g.h_scale.scale, g.align_corners, h2_min, h2_max);
  trim_output_range_cubic<accscalar_t>(
      w1, g.w_scale.scale, g.align_corners, w2_min, w2_max);
  // An output reads this input iff its source position is within two pixels.
  const accscalar_t h_lo = static_cast<accscalar_t>(h1 - 2);
  const accscalar_t h_hi = static_cast<accscalar_t>(h1 + 2);
  const accscalar_t w_lo = static_cast<accscalar_t>(w1 - 2);
  const accscalar_t w_hi = static_cast<accscalar_t>(w1 + 2);
  for (int h2 = h2_min; h2 <= h2_max; h2++) {
    const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
        g.h_scale.scale, h2, g.align_corners, /*cubic=*/true);
    if (h1r < h_lo || h1r >= h_hi) {
      continue;
    }
    const accscalar_t y_coeff =
        cubic_weight<accscalar_t>(fabs(h1r - static_cast<accscalar_t>(h1)));
    const scalar_t* orow =
        odata + idx_cl<index_t>(n, h2, w2_min, c, g.height2, g.width2, g.channels);
    for (int w2 = w2_min; w2 <= w2_max; w2++, orow += g.channels) {
      const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
          g.w_scale.scale, w2, g.align_corners, /*cubic=*/true);
      if (w1r < w_lo || w1r >= w_hi) {
        continue;
      }
      const accscalar_t x_coeff =
          cubic_weight<accscalar_t>(fabs(w1r - static_cast<accscalar_t>(w1)));
      accumulate_channel_vector<scalar_t, accscalar_t, vec_size>(
          acc, orow, y_coeff * x_coeff);
    }
  }
}

// Border input pixel, which can be read by several taps that clamping folds
// onto the same position; each of them contributes separately.
template <typename scalar_t, typename accscalar_t, typename index_t, int vec_size>
__device__ __forceinline__ void cubic_gather_border_nhwc(
    const index_t n,
    const int h1,
    const int w1,
    const int c,
    const CubicGeometry<accscalar_t>& g,
    const scalar_t* __restrict__ odata,
    accscalar_t (&acc)[vec_size]) {
  int h2_min, h2_max, w2_min, w2_max;
  compute_output_range_cubic<accscalar_t>(
      h1, g.h_scale, g.height2, g.align_corners, h2_min, h2_max);
  compute_output_range_cubic<accscalar_t>(
      w1, g.w_scale, g.width2, g.align_corners, w2_min, w2_max);

  for (int h2 = h2_min; h2 <= h2_max; h2++) {
    const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
        g.h_scale.scale, h2, g.align_corners, /*cubic=*/true);
    const accscalar_t h1_floored = std::floor(h1r);
    const int64_t h1_base = static_cast<int64_t>(h1_floored);
    accscalar_t y_coeffs[4];
    get_cubic_upsampling_coefficients<accscalar_t>(y_coeffs, h1r - h1_floored);

    int y_taps[4];
    int y_count = 0;
    for (int i = 0; i < 4; i++) {
      if (max(min(static_cast<int>(h1_base - 1 + i), g.height1 - 1), 0) == h1) {
        y_taps[y_count++] = i;
      }
    }
    if (y_count == 0) {
      continue;
    }

    const scalar_t* orow =
        odata + idx_cl<index_t>(n, h2, w2_min, c, g.height2, g.width2, g.channels);
    for (int w2 = w2_min; w2 <= w2_max; w2++, orow += g.channels) {
      const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
          g.w_scale.scale, w2, g.align_corners, /*cubic=*/true);
      const accscalar_t w1_floored = std::floor(w1r);
      const int64_t w1_base = static_cast<int64_t>(w1_floored);
      accscalar_t x_coeffs[4];
      get_cubic_upsampling_coefficients<accscalar_t>(x_coeffs, w1r - w1_floored);

      for (int j = 0; j < 4; j++) {
        if (max(min(static_cast<int>(w1_base - 1 + j), g.width1 - 1), 0) != w1) {
          continue;
        }
        for (int yi = 0; yi < y_count; yi++) {
          const accscalar_t weight = y_coeffs[y_taps[yi]] * x_coeffs[j];
          accumulate_channel_vector<scalar_t, accscalar_t, vec_size>(
              acc, orow, weight);
        }
      }
    }
  }
}

// Input-centric gather over the channels-last layout: each thread owns one
// input pixel and `vec_size` of its channels, and accumulates the contributions
// of all output elements that read it in a fixed order, so no atomics are
// required. A thread owns `tile_w` consecutive pixels of a row, so that the
// pixels share one pass over their combined output window and, along the row,
// the taps they have in common.
template <
    typename scalar_t,
    typename accscalar_t,
    typename index_t,
    int vec_size,
    int tile_w>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bicubic2d_backward_gather_nhwc_out_frame(
    const index_t numel,
    const CubicGeometry<accscalar_t> geometry,
    scalar_t* __restrict__ idata,
    const scalar_t* __restrict__ odata) {
  const int channel_vectors = geometry.channels / vec_size;
  // 64-bit intermediate: width1 can be close to INT_MAX and the rounding-up
  // addition must not overflow.
  const int width1_tiles = static_cast<int>(
      (static_cast<int64_t>(geometry.width1) + tile_w - 1) / tile_w);
  // The stride is computed in 64 bits: for a 32-bit index_t the product of the
  // block size and the grid size can exceed INT32_MAX and wrap.
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t loop_index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       loop_index < static_cast<int64_t>(numel);
       loop_index += stride) {
    index_t rest = static_cast<index_t>(loop_index);
    const int c = static_cast<int>(rest % channel_vectors) * vec_size;
    rest /= channel_vectors;
    const int w1 = static_cast<int>(rest % width1_tiles) * tile_w;
    rest /= width1_tiles;
    const int h1 = static_cast<int>(rest % geometry.height1);
    const index_t n = rest / geometry.height1;

    const bool interior_h = h1 > 0 && h1 < geometry.height1 - 1;
    scalar_t* dst = idata +
        idx_cl<index_t>(n, h1, w1, c, geometry.height1, geometry.width1, geometry.channels);
    if (interior_h && w1 > 0 && w1 + tile_w < geometry.width1) {
      accscalar_t acc[tile_w][vec_size] = {};
      cubic_gather_group_inner_nhwc<scalar_t, accscalar_t, index_t, vec_size, tile_w>(
          n, h1, w1, c, geometry, odata, acc);
#pragma unroll
      for (int k = 0; k < tile_w; ++k, dst += geometry.channels) {
        store_channel_vector<scalar_t, accscalar_t, vec_size>(dst, acc[k]);
      }
    } else {
      // Partial tile, or a tile touching a border, where clamping folds several
      // taps onto one pixel and those have to be enumerated. The last tile of a
      // row is short unless the width is a multiple of tile_w.
      const int count = min(tile_w, geometry.width1 - w1);
      for (int k = 0; k < count; ++k, dst += geometry.channels) {
        const int w1k = w1 + k;
        accscalar_t acc[vec_size] = {};
        if (interior_h && w1k > 0 && w1k < geometry.width1 - 1) {
          cubic_gather_inner_nhwc<scalar_t, accscalar_t, index_t, vec_size>(
              n, h1, w1k, c, geometry, odata, acc);
        } else {
          cubic_gather_border_nhwc<scalar_t, accscalar_t, index_t, vec_size>(
              n, h1, w1k, c, geometry, odata, acc);
        }
        store_channel_vector<scalar_t, accscalar_t, vec_size>(dst, acc);
      }
    }
  }
}

template <typename scalar_t, typename accscalar_t>
struct BicubicGatherArgs {
  int64_t nbatch;
  CubicGeometry<accscalar_t> geometry;
  int num_threads;
  cudaStream_t stream;
  scalar_t* idata;
  const scalar_t* odata;
};

template <typename scalar_t, typename accscalar_t, typename index_t, int vec_size>
static void launch_upsample_bicubic2d_backward_gather(
    const BicubicGatherArgs<scalar_t, accscalar_t>& args) {
  const int64_t channel_vectors = args.geometry.channels / vec_size;
  const int64_t width1_tiles = (args.geometry.width1 + kGatherTileW - 1) / kGatherTileW;
  const int64_t total =
      args.nbatch * args.geometry.height1 * width1_tiles * channel_vectors;
  const size_t numel = static_cast<size_t>(total);
  const size_t max_grid = static_cast<size_t>(
      at::cuda::getCurrentDeviceProperties()->maxGridSize[0]);
  const size_t num_blocks = std::min(
      ceil_div(numel, static_cast<size_t>(args.num_threads)), max_grid);
  upsample_bicubic2d_backward_gather_nhwc_out_frame<
      scalar_t, accscalar_t, index_t, vec_size, kGatherTileW>
      <<<num_blocks, args.num_threads, 0, args.stream>>>(
          static_cast<index_t>(numel),
          args.geometry,
          args.idata,
          args.odata);
}

#endif

template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bicubic2d_out_frame(
    const int num_elements,
    const accscalar_t height_scale,
    const accscalar_t width_scale,
    const bool align_corners,
    const PackedTensorAccessor64<const scalar_t, 4> idata,
    PackedTensorAccessor64<scalar_t, 4> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int input_height = idata.size(2);
  const int input_width = idata.size(3);
  const int output_height = odata.size(2);
  const int output_width = odata.size(3);

  if (index >= num_elements) {
    return;
  }

  // Special case: input and output are the same size, just copy
  const int output_x = index % output_width;
  const int output_y = index / output_width;

  if (input_height == output_height && input_width == output_width) {
    for (int n = 0; n < batchsize; n++) {
      for (int c = 0; c < channels; c++) {
        const scalar_t val = idata[n][c][output_y][output_x];
        odata[n][c][output_y][output_x] = val;
      }
    }
    return;
  }

  // Interpolation kernel
  accscalar_t real_x = area_pixel_compute_source_index(
      width_scale, output_x, align_corners, /*cubic=*/true);
  int in_x = floorf(real_x);
  accscalar_t t_x = real_x - in_x;

  accscalar_t real_y = area_pixel_compute_source_index(
      height_scale, output_y, align_corners, /*cubic=*/true);
  int in_y = floorf(real_y);
  accscalar_t t_y = real_y - in_y;

  for (int n = 0; n < batchsize; n++) {
    for (int c = 0; c < channels; c++) {
      accscalar_t coefficients[4];

      for (int k = 0; k < 4; k++) {
        coefficients[k] = cubic_interp1d(
            upsample_get_value_bounded<scalar_t>(
                idata, n, c, input_height, input_width, in_y - 1 + k, in_x - 1),
            upsample_get_value_bounded<scalar_t>(
                idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 0),
            upsample_get_value_bounded<scalar_t>(
                idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 1),
            upsample_get_value_bounded<scalar_t>(
                idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 2),
            t_x);
      }

      odata[n][c][output_y][output_x] = static_cast<scalar_t>(cubic_interp1d(
          coefficients[0],
          coefficients[1],
          coefficients[2],
          coefficients[3],
          t_y));
    }
  }
}

// Parallelized across batch*channels via blockIdx.z.
// Faster than upsample_bicubic2d_out_frame when the output spatial size is
// small (e.g. Kimi K2.5 position embeddings: 64x64 to 74x74 with 1152 channels).
template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bicubic2d_out_frame_parallel(
    const int num_elements,
    const accscalar_t height_scale,
    const accscalar_t width_scale,
    const bool align_corners,
    const PackedTensorAccessor64<const scalar_t, 4> idata,
    PackedTensorAccessor64<scalar_t, 4> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int input_height = idata.size(2);
  const int input_width = idata.size(3);
  const int output_height = odata.size(2);
  const int output_width = odata.size(3);

  if (index >= num_elements) {
    return;
  }

  const int output_x = index % output_width;
  const int output_y = index / output_width;

  if (input_height == output_height && input_width == output_width) {
    for (int i = blockIdx.z; i < batchsize * channels; i += gridDim.z) {
      int n = i / channels;
      int c = i % channels;
      const scalar_t val = idata[n][c][output_y][output_x];
      odata[n][c][output_y][output_x] = val;
    }
    return;
  }

  accscalar_t real_x = area_pixel_compute_source_index(
      width_scale, output_x, align_corners, /*cubic=*/true);
  int in_x = floorf(real_x);
  accscalar_t t_x = real_x - in_x;

  accscalar_t real_y = area_pixel_compute_source_index(
      height_scale, output_y, align_corners, /*cubic=*/true);
  int in_y = floorf(real_y);
  accscalar_t t_y = real_y - in_y;

  for (int i = blockIdx.z; i < batchsize * channels; i += gridDim.z) {
    int n = i / channels;
    int c = i % channels;
    accscalar_t coefficients[4];

    for (const auto k : c10::irange(4)) {
      coefficients[k] = cubic_interp1d(
          upsample_get_value_bounded<scalar_t>(
              idata, n, c, input_height, input_width, in_y - 1 + k, in_x - 1),
          upsample_get_value_bounded<scalar_t>(
              idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 0),
          upsample_get_value_bounded<scalar_t>(
              idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 1),
          upsample_get_value_bounded<scalar_t>(
              idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 2),
          t_x);
    }

    odata[n][c][output_y][output_x] = static_cast<scalar_t>(cubic_interp1d(
        coefficients[0],
        coefficients[1],
        coefficients[2],
        coefficients[3],
        t_y));
  }
}

// Backward (adjoint) operation 1 <- 2 (accumulates)
template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bicubic2d_backward_out_frame(
    const int num_elements,
    const accscalar_t height_scale,
    const accscalar_t width_scale,
    const bool align_corners,
    PackedTensorAccessor64<scalar_t, 4> idata,
    const PackedTensorAccessor64<const scalar_t, 4> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int input_height = idata.size(2);
  const int input_width = idata.size(3);
  const int output_height = odata.size(2);
  const int output_width = odata.size(3);

  if (index >= num_elements) {
    return;
  }

  const int output_x = index % output_width;
  const int output_y = index / output_width;
  // special case: output_xust copy
  if (input_height == output_height && input_width == output_width) {
    for (int n = 0; n < batchsize; n++) {
      for (int c = 0; c < channels; ++c) {
        const scalar_t val = odata[n][c][output_y][output_x];
        idata[n][c][output_y][output_x] = val;
      }
    }
    return;
  }

  accscalar_t real_x = area_pixel_compute_source_index(
      width_scale, output_x, align_corners, /*cubic=*/true);
  int input_x = floorf(real_x);
  accscalar_t t_x = real_x - input_x;

  accscalar_t real_y = area_pixel_compute_source_index(
      height_scale, output_y, align_corners, /*cubic=*/true);
  int input_y = floorf(real_y);
  accscalar_t t_y = real_y - input_y;

  accscalar_t x_coeffs[4];
  accscalar_t y_coeffs[4];

  get_cubic_upsampling_coefficients(x_coeffs, t_x);
  get_cubic_upsampling_coefficients(y_coeffs, t_y);

  for (int n = 0; n < batchsize; n++) {
    for (int c = 0; c < channels; ++c) {
      scalar_t out_value = odata[n][c][output_y][output_x];
      for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
          upsample_increment_value_bounded<scalar_t, accscalar_t>(
              idata,
              n,
              c,
              input_height,
              input_width,
              input_y - 1 + i,
              input_x - 1 + j,
              out_value * y_coeffs[i] * x_coeffs[j]);
        }
      }
    }
  }
}

static void upsample_bicubic2d_out_cuda_template(
    const Tensor& output,
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TensorArg input_arg{input, "input", 1}, output_arg{output, "output", 2};
  checkAllSameGPU(__func__, {input_arg, output_arg});

  int output_height = output_size[0];
  int output_width = output_size[1];

  int input_height = input.size(2);
  int input_width = input.size(3);

  const int num_output_elements = output_height * output_width;
  const int max_threads = std::min(
      at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);

  // Launch kernel
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      input.scalar_type(), "upsample_bicubic2d_out_frame", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = input.packed_accessor64<const scalar_t, 4>();
        auto odata = output.packed_accessor64<scalar_t, 4>();

        // Get scaling factors
        const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
            input_height, output_height, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales_w);

        const int num_blocks = ceil_div(num_output_elements, max_threads);

        // For small output spatial sizes the original kernel underutilizes
        // the GPU because it loops over batch*channels sequentially.
        // The parallel variant spreads that work across blockIdx.z instead.
        // Threshold of 18432 covers all VLM position embedding resizing
        // shapes (up to ~130x130 grids from 2048x2048 images) while
        // staying well below the crossover point where the original
        // kernel catches up (~65k+ output elements).
        if (num_output_elements <= 18432 && input.size(0) * input.size(1) > 0) {
          int* maxGridSize = at::cuda::getCurrentDeviceProperties()->maxGridSize;
          int grid_z = std::min<int>(maxGridSize[2],
                                     input.size(0) * input.size(1));
          dim3 grid(num_blocks, 1, grid_z);
          upsample_bicubic2d_out_frame_parallel<scalar_t, accscalar_t>
              <<<grid, max_threads, 0, stream>>>(
                  num_output_elements,
                  rheight,
                  rwidth,
                  align_corners,
                  idata,
                  odata);
        } else {
          upsample_bicubic2d_out_frame<scalar_t, accscalar_t>
              <<<num_blocks, max_threads, 0, stream>>>(
                  num_output_elements,
                  rheight,
                  rwidth,
                  align_corners,
                  idata,
                  odata);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

static void upsample_bicubic2d_backward_out_cuda_template(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TensorArg grad_input_arg{grad_input, "grad_input", 1},
      grad_output_arg{grad_output_, "grad_output_", 2};
  checkAllSameGPU(__func__, {grad_output_arg, grad_input_arg});

  int output_height = output_size[0];
  int output_width = output_size[1];

  int input_height = input_size[2];
  int input_width = input_size[3];

  Tensor grad_output = grad_output_.contiguous();

  grad_input.zero_();

  const int num_kernels = output_height * output_width;
  const int num_threads = std::min(
      at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      grad_output.scalar_type(), "upsample_bicubic2d_backward_out_frame", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = grad_input.packed_accessor64<scalar_t, 4>();
        auto odata = grad_output.packed_accessor64<const scalar_t, 4>();

        const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
            input_height, output_height, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales_w);

        upsample_bicubic2d_backward_out_frame<scalar_t, accscalar_t>
            <<<ceil_div(num_kernels, num_threads),
               num_threads,
               0,
               stream>>>(
                num_kernels, rheight, rwidth, align_corners, idata, odata);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

#ifndef USE_ROCM
static void upsample_bicubic2d_backward_out_cuda_template_deterministic(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TensorArg grad_input_arg{grad_input, "grad_input", 1},
      grad_output_arg{grad_output_, "grad_output_", 2};
  checkAllSameGPU(__func__, {grad_output_arg, grad_input_arg});

  const int64_t nbatch = input_size[0];
  const int64_t channels = input_size[1];

  if (grad_input.numel() == 0) {
    return;
  }

  if (grad_output_.sizes() == grad_input.sizes()) {
    grad_input.copy_(grad_output_);
    return;
  }

  TORCH_CHECK(
      output_size[0] <= std::numeric_limits<int>::max() &&
          output_size[1] <= std::numeric_limits<int>::max() &&
          input_size[2] <= std::numeric_limits<int>::max() &&
          input_size[3] <= std::numeric_limits<int>::max(),
      "upsample_bicubic2d_backward: size exceeds ", std::numeric_limits<int>::max());
  const int output_height = static_cast<int>(output_size[0]);
  const int output_width = static_cast<int>(output_size[1]);
  const int input_height = static_cast<int>(input_size[2]);
  const int input_width = static_cast<int>(input_size[3]);

  const int num_threads = std::min(
      at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      grad_output_.scalar_type(), "upsample_bicubic2d_backward_gather", [&] {
    using accscalar_t = at::acc_type<scalar_t, true>;

    const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
        input_height, output_height, align_corners, scales_h);
    const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
        input_width, output_width, align_corners, scales_w);
    // A zero scale means the axis has a single output that reads every input;
    // keep the reciprocal finite so the device side can rely on it.
    const accscalar_t irheight = rheight > 0 ? 1 / rheight : 1;
    const accscalar_t irwidth = rwidth > 0 ? 1 / rwidth : 1;
    const CubicScale<accscalar_t> h_scale{rheight, irheight};
    const CubicScale<accscalar_t> w_scale{rwidth, irwidth};

    // The gather runs on the channels-last layout, where the channels of a pixel
    // are contiguous and can be loaded as one vector; other layouts are
    // transposed into it and back.
    const bool channels_last = grad_input.is_contiguous(at::MemoryFormat::ChannelsLast);
    Tensor grad_input_nhwc = channels_last
        ? grad_input
        : at::empty(
              grad_input.sizes(),
              grad_input.options().memory_format(at::MemoryFormat::ChannelsLast));
    Tensor grad_output = grad_output_.contiguous(at::MemoryFormat::ChannelsLast);

    constexpr int max_vec_size = 16 / sizeof(scalar_t);
    const bool vectorized = max_vec_size > 1 && channels % max_vec_size == 0 &&
        memory::can_vectorize_up_to<scalar_t>(reinterpret_cast<const char*>(
            grad_input_nhwc.const_data_ptr<scalar_t>())) >= max_vec_size &&
        memory::can_vectorize_up_to<scalar_t>(reinterpret_cast<const char*>(
            grad_output.const_data_ptr<scalar_t>())) >= max_vec_size;

    BicubicGatherArgs<scalar_t, accscalar_t> args;
    args.nbatch = nbatch;    args.geometry.height1 = input_height;
    args.geometry.width1 = input_width;
    args.geometry.height2 = output_height;
    args.geometry.width2 = output_width;
    args.geometry.channels = channels;
    args.geometry.h_scale = h_scale;
    args.geometry.w_scale = w_scale;
    args.geometry.align_corners = align_corners;
    args.num_threads = num_threads;
    args.stream = stream;
    args.idata = grad_input_nhwc.mutable_data_ptr<scalar_t>();
    args.odata = grad_output.const_data_ptr<scalar_t>();

    if (canUse32BitIndexMath(grad_input_nhwc) && canUse32BitIndexMath(grad_output)) {
      if (vectorized) {
        launch_upsample_bicubic2d_backward_gather<
            scalar_t, accscalar_t, int32_t, max_vec_size>(args);
      } else {
        launch_upsample_bicubic2d_backward_gather<
            scalar_t, accscalar_t, int32_t, 1>(args);
      }
    } else {
      if (vectorized) {
        launch_upsample_bicubic2d_backward_gather<
            scalar_t, accscalar_t, int64_t, max_vec_size>(args);
      } else {
        launch_upsample_bicubic2d_backward_gather<
            scalar_t, accscalar_t, int64_t, 1>(args);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (!channels_last) {
      grad_input.copy_(grad_input_nhwc);
    }
  });
}
#endif

} // namespace

TORCH_IMPL_FUNC(upsample_bicubic2d_out_cuda) (
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    const Tensor& output) {
  upsample_bicubic2d_out_cuda_template(output, input, output_size, align_corners, scales_h, scales_w);
}

TORCH_IMPL_FUNC(upsample_bicubic2d_backward_out_cuda) (
    const Tensor& grad_output,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    const Tensor& grad_input) {
#ifdef USE_ROCM
  // See Note [Writing Nondeterministic Operations]
  // Nondeterministic because of atomicAdd usage
  globalContext().alertNotDeterministic("upsample_bicubic2d_backward_out_cuda");
  upsample_bicubic2d_backward_out_cuda_template(
      grad_input, grad_output, output_size, input_size, align_corners, scales_h, scales_w);
#else
  // See Note [Enabling Deterministic Operations]
  // Use alternate implementation which avoids atomicAdd
  if (globalContext().deterministicAlgorithms()) {
    upsample_bicubic2d_backward_out_cuda_template_deterministic(
        grad_input, grad_output, output_size, input_size, align_corners, scales_h, scales_w);
  } else {
    upsample_bicubic2d_backward_out_cuda_template(
        grad_input, grad_output, output_size, input_size, align_corners, scales_h, scales_w);
  }
#endif
}

} // namespace at::native
