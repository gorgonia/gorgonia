#include <metal_stdlib>
using namespace metal;

struct Params {
	uint u[20];
	float f[12];
};

// ELEMENT-WISE

static float pow_f32(float x, float y) {
	if (y == 0.0f) return 1.0f;
	if (x == 0.0f) return y > 0.0f ? 0.0f : INFINITY;
	if (x < 0.0f) {
		float r = rint(y);
		if (r == y) {
			float p = pow(-x, y);
			return (fmod(fabs(r), 2.0f) == 1.0f) ? -p : p;
		}
	}
	return pow(x, y);
}

#define BINARY(name, expr) \
kernel void name(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device float *out [[buffer(2)]], \
		constant Params &p [[buffer(3)]], uint i [[thread_position_in_grid]]) { \
	float x = a[i], y = b[i]; \
	out[i] = expr; \
} \
kernel void name##_scalar(device const float *a [[buffer(0)]], device float *out [[buffer(1)]], \
		constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) { \
	float x = a[i], y = p.f[0]; \
	out[i] = expr; \
} \
kernel void name##_scalar_left(device const float *b [[buffer(0)]], device float *out [[buffer(1)]], \
		constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) { \
	float x = p.f[0], y = b[i]; \
	out[i] = expr; \
}
BINARY(add, x + y)
BINARY(sub, x - y)
BINARY(mul, x * y)
BINARY(div, x / y)
BINARY(pow_op, pow_f32(x, y))
BINARY(lt, x < y ? 1.0f : 0.0f)
BINARY(gt, x > y ? 1.0f : 0.0f)
BINARY(lte, x <= y ? 1.0f : 0.0f)
BINARY(gte, x >= y ? 1.0f : 0.0f)
BINARY(eq, x == y ? 1.0f : 0.0f)
BINARY(ne, x != y ? 1.0f : 0.0f)

static float log1p_f32(float x) {
	float u = 1.0f + x;
	if (u == 1.0f) return x;
	if (isinf(u)) return x > 0 ? log(x) : x;
	return log(u) * (x / (u - 1.0f));
}

static float expm1_f32(float x) {
	if (fabs(x) < 0.25f) {
		return x * (1.0f + x * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f + x * (1.0f / 120.0f + x * (1.0f / 720.0f))))));
	}
	return exp(x) - 1.0f;
}

#define UNARY(name, expr) \
kernel void unary_##name(device const float *a [[buffer(0)]], device float *out [[buffer(1)]], \
		constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) { \
	float x = a[i]; \
	out[i] = expr; \
}
UNARY(abs, fabs(x))
UNARY(sign, x > 0 ? 1.0f : (x < 0 ? -1.0f : x))
UNARY(ceil, ceil(x))
UNARY(floor, floor(x))
UNARY(sin, sin(x))
UNARY(cos, cos(x))
UNARY(exp, exp(x))
UNARY(ln, log(x))
UNARY(log2, log2(x))
UNARY(neg, -x)
UNARY(square, x * x)
UNARY(sqrt, sqrt(x))
UNARY(inv, 1.0f / x)
UNARY(inv_sqrt, 1.0f / sqrt(x))
UNARY(cube, x * x * x)
UNARY(tanh, isnan(x) ? x : tanh(clamp(x, -20.0f, 20.0f)))
UNARY(sigmoid, x < -88.0f ? 0.0f : (x > 15.0f ? 1.0f : 1.0f / (1.0f + exp(-x))))
UNARY(log1p, log1p_f32(x))
UNARY(expm1, expm1_f32(x))
UNARY(softplus, x < -103.0f ? 0.0f : (x > 14.0f ? x : log1p_f32(exp(x))))

// erfc has a relative error of about 1e-7 (Numerical Recipes, erfcc).
static float erfc(float x) {
	float z = abs(x), t = 1 / (1 + 0.5f * z);
	float r = t * exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f +
		t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
	return x >= 0 ? r : 2 - r;
}

static float normCDF(float x) { return 0.5f * erfc(-x * M_SQRT1_2_F); }

kernel void gelu(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant Params &p [[buffer(2)]],
		uint i [[thread_position_in_grid]]) {
	out[i] = x[i] * normCDF(clamp(x[i], -16.0f, 16.0f));
}

kernel void gelu_diff(device const float *x [[buffer(0)]], device const float *grad [[buffer(1)]], device float *out [[buffer(2)]],
		constant Params &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
	float v = clamp(x[i], -16.0f, 16.0f);
	out[i] = grad[i] * (normCDF(v) + v * exp(-0.5f * v * v) * 0.3989422804f);
}

static float sigmoid_f32(float x) {
	if (x >= 0.0f) return 1.0f / (1.0f + exp(-x));
	float e = exp(x);
	return e / (1.0f + e);
}

kernel void silu(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant Params &p [[buffer(2)]],
		uint i [[thread_position_in_grid]]) {
	float v = x[i];
	out[i] = v * sigmoid_f32(v);
}

kernel void silu_diff(device const float *x [[buffer(0)]], device const float *grad [[buffer(1)]], device float *out [[buffer(2)]],
		constant Params &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
	float v = x[i];
	float s = sigmoid_f32(v);
	float vc = clamp(v, -87.0f, 87.0f);
	out[i] = grad[i] * s * (1.0f + vc * (1.0f - s));
}

// u[0] = opCode (0:add, 1:sub, 2:mul, 3:div), u[1] = ndims (<= 6),
// u[2..7] = dim sizes, u[8..13] = strides in a, u[14..19] = strides in b.
kernel void broadcast_binop(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]], device float *out [[buffer(2)]],
		constant Params &p [[buffer(3)]], uint id [[thread_position_in_grid]]) {
	uint opCode = p.u[0], nd = p.u[1];
	uint rem = id, offA = 0, offB = 0;
	for (uint d = 0; d < nd; d++) {
		uint n = p.u[2 + d];
		uint idx = rem % n;
		rem /= n;
		offA += idx * p.u[8 + d];
		offB += idx * p.u[14 + d];
	}
	float x = a[offA], y = b[offB];
	switch (opCode) {
	case 0: out[id] = x + y; break;
	case 1: out[id] = x - y; break;
	case 2: out[id] = x * y; break;
	default: out[id] = x / y; break;
	}
}

// Multiplies each sample (y) of size x with a number. Samples with 0 become 0, also if there are infinities.
kernel void scale_samples(device const float *a [[buffer(0)]], device const float *scales [[buffer(1)]], device float *out [[buffer(2)]],
		constant Params &p [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
	uint i = at.y * p.u[0] + at.x;
	float s = scales[at.y];
	out[i] = s == 0 ? 0 : a[i] * s;
}

// Adds a vector to all rows.
kernel void add_row(device float *a [[buffer(0)]], device const float *b [[buffer(1)]], constant Params &p [[buffer(2)]],
		uint2 at [[thread_position_in_grid]]) {
	a[at.y * p.u[0] + at.x] += b[at.x];
}

// SHAPES

// Each thread computes an element of the output. u[0:4] are the strides of the input for each axis of the output,
// and u[4:8] the shape of the output.
kernel void transpose(device const float *a [[buffer(0)]], device float *out [[buffer(1)]], constant Params &p [[buffer(2)]],
		uint id [[thread_position_in_grid]]) {
	constant uint *s = p.u, *shape = p.u + 4;
	uint x = id % shape[3], y = id / shape[3], z = y / shape[2];
	out[id] = a[x * s[3] + y % shape[2] * s[2] + z % shape[1] * s[1] + z / shape[1] * s[0]];
}

// Repeats along an axis: the grid is (elements after the axis, size of the axis in the output, elements before the axis).
kernel void repeat(device const float *a [[buffer(0)]], device float *out [[buffer(1)]], constant Params &p [[buffer(2)]],
		uint3 at [[thread_position_in_grid]]) {
	uint inner = p.u[0], size = p.u[1], times = p.u[2];
	out[(at.z * size * times + at.y) * inner + at.x] = a[(at.z * size + at.y / times) * inner + at.x];
}

// Slices along an axis: u[0..4] = {inner, inAxis, outAxis, start, step}; grid = (inner, outAxis, outer).
kernel void slice_copy(device const float *a [[buffer(0)]], device float *out [[buffer(1)]], constant Params &p [[buffer(2)]],
		uint3 at [[thread_position_in_grid]]) {
	uint inner = p.u[0], inAxis = p.u[1], outAxis = p.u[2], start = p.u[3], step = p.u[4];
	out[(at.z * outAxis + at.y) * inner + at.x] = a[(at.z * inAxis + start + at.y * step) * inner + at.x];
}

// Scatters a slice gradient into a zeroed destination: u[0..4] = {inner, inAxis, outAxis, start, step}; grid = (inner, outAxis, outer).
kernel void slice_scatter(device const float *incr [[buffer(0)]], device float *out [[buffer(1)]], constant Params &p [[buffer(2)]],
		uint3 at [[thread_position_in_grid]]) {
	uint inner = p.u[0], inAxis = p.u[1], outAxis = p.u[2], start = p.u[3], step = p.u[4];
	out[(at.z * inAxis + start + at.y * step) * inner + at.x] = incr[(at.z * outAxis + at.y) * inner + at.x];
}

// Interleaved RoPE: u[0] = headDim/2, u[1] = seqLen, u[2] = inverse (0 or 1); grid = (halfDim, seqLen, outer).
kernel void rope(device const float *x [[buffer(0)]], device const float *cosT [[buffer(1)]], device const float *sinT [[buffer(2)]],
		device float *out [[buffer(3)]], constant Params &p [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
	uint halfDim = p.u[0], seqLen = p.u[1], inv = p.u[2];
	uint base = ((at.z * seqLen + at.y) * halfDim + at.x) * 2;
	uint csIdx = at.y * halfDim + at.x;
	float x0 = x[base], x1 = x[base + 1];
	float c = cosT[csIdx], s = inv ? -sinT[csIdx] : sinT[csIdx];
	out[base] = x0 * c - x1 * s;
	out[base + 1] = x0 * s + x1 * c;
}

// Embedding gather: u[0] = dim; grid = (dim, numIndices, 1).
kernel void embedding_gather(device const float *weight [[buffer(0)]], device const uint *indices [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
	uint d = p.u[0];
	uint tok = indices[at.y];
	out[at.y * d + at.x] = weight[tok * d + at.x];
}

// Deterministic embedding backward via compact CSR over unique token IDs.
// csr layout: uniqToks[U], offsets[U+1], posList[N]; u[0] = dim, u[1] = U; grid = (dim, U, 1).
kernel void embedding_diff_csr(device const float *grad [[buffer(0)]], device const uint *csr [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
	uint d = p.u[0], u = p.u[1];
	uint tok = csr[at.y];
	uint start = csr[u + at.y];
	uint end = csr[u + at.y + 1];
	device const uint *posList = csr + 2 * u + 1;
	float sum = 0.0f;
	for (uint k = start; k < end; k++) {
		sum += grad[posList[k] * d + at.x];
	}
	out[tok * d + at.x] = sum;
}

// Sums n = u[1] elements along an axis: the grid is (elements after the axis, elements before the axis).
kernel void sum_axis(device const float *a [[buffer(0)]], device float *out [[buffer(1)]], constant Params &p [[buffer(2)]],
		uint2 at [[thread_position_in_grid]]) {
	uint inner = p.u[0], n = p.u[1];
	float sum = 0;
	for (uint i = 0; i < n; i++) sum += a[(at.y * n + i) * inner + at.x];
	out[at.y * inner + at.x] = sum;
}

// Sums a part (y) of the n = u[1] rows of size u[0].
kernel void sum_rows(device const float *a [[buffer(0)]], device float *out [[buffer(1)]], constant Params &p [[buffer(2)]],
		uint2 at [[thread_position_in_grid]]) {
	uint c = p.u[0], n = p.u[1], parts = p.u[2];
	float sum = 0;
	for (uint i = at.y * n / parts; i < (at.y + 1) * n / parts; i++) sum += a[i * c + at.x];
	out[at.y * c + at.x] = sum;
}

// LAYER NORM. A SIMD group works on each row: every thread takes one in 32 elements.

#define ROW uint row [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]

static float2 moments(device const float *x, uint c, float eps, uint lane) {
	float sum = 0;
	for (uint j = lane; j < c; j += 32) sum += x[j];
	float mean = simd_sum(sum) / c;
	sum = 0;
	for (uint j = lane; j < c; j += 32) sum += (x[j] - mean) * (x[j] - mean);
	return float2(mean, 1 / sqrt(simd_sum(sum) / c + eps));
}

kernel void layer_norm(device const float *x [[buffer(0)]], device const float *scale [[buffer(1)]], device const float *bias [[buffer(2)]],
		device float *out [[buffer(3)]], constant Params &p [[buffer(4)]], ROW) {
	uint c = p.u[0];
	x += row * c;
	out += row * c;
	float2 m = moments(x, c, p.f[0], lane);
	for (uint j = lane; j < c; j += 32) out[j] = (x[j] - m.x) * m.y * scale[j] + bias[j];
}

// The normalized x, multiplied with the gradient. The sum of the rows is the gradient of the scale.
kernel void layer_norm_diff_scale(device const float *grad [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]],
		constant Params &p [[buffer(3)]], ROW) {
	uint c = p.u[0];
	x += row * c;
	grad += row * c;
	out += row * c;
	float2 m = moments(x, c, p.f[0], lane);
	for (uint j = lane; j < c; j += 32) out[j] = (x[j] - m.x) * m.y * grad[j];
}

kernel void layer_norm_diff(device const float *grad [[buffer(0)]], device const float *x [[buffer(1)]], device const float *scale [[buffer(2)]],
		device float *out [[buffer(3)]], constant Params &p [[buffer(4)]], ROW) {
	uint c = p.u[0];
	x += row * c;
	grad += row * c;
	out += row * c;
	float2 m = moments(x, c, p.f[0], lane);
	float sum = 0, sumZ = 0;
	for (uint j = lane; j < c; j += 32) {
		float g = grad[j] * scale[j];
		sum += g;
		sumZ += g * (x[j] - m.x);
	}
	float mean = simd_sum(sum) / c, slope = simd_sum(sumZ) * m.y * m.y / c;
	for (uint j = lane; j < c; j += 32) out[j] = (grad[j] * scale[j] - mean - (x[j] - m.x) * slope) * m.y;
}

// RMS NORM. A SIMD group works on each row.

static float rms_inv(device const float *x, uint c, float eps, uint lane) {
	float sumSq = 0.0f;
	for (uint j = lane; j < c; j += 32) sumSq += x[j] * x[j];
	return 1.0f / sqrt(simd_sum(sumSq) / float(c) + eps);
}

kernel void rms_norm(device const float *x [[buffer(0)]], device const float *scale [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], ROW) {
	uint c = p.u[0];
	x += row * c;
	out += row * c;
	float invRMS = rms_inv(x, c, p.f[0], lane);
	for (uint j = lane; j < c; j += 32) out[j] = x[j] * invRMS * scale[j];
}

kernel void rms_norm_diff_scale(device const float *grad [[buffer(0)]], device const float *x [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], ROW) {
	uint c = p.u[0];
	grad += row * c;
	x += row * c;
	out += row * c;
	float invRMS = rms_inv(x, c, p.f[0], lane);
	for (uint j = lane; j < c; j += 32) out[j] = grad[j] * x[j] * invRMS;
}

kernel void rms_norm_diff(device const float *grad [[buffer(0)]], device const float *x [[buffer(1)]],
		device const float *scale [[buffer(2)]], device float *out [[buffer(3)]], constant Params &p [[buffer(4)]], ROW) {
	uint c = p.u[0];
	grad += row * c;
	x += row * c;
	out += row * c;
	float invRMS = rms_inv(x, c, p.f[0], lane);
	float dot = 0.0f;
	for (uint j = lane; j < c; j += 32) dot += grad[j] * scale[j] * x[j];
	float coeff = simd_sum(dot) * invRMS * invRMS * invRMS / float(c);
	for (uint j = lane; j < c; j += 32) out[j] = grad[j] * scale[j] * invRMS - x[j] * coeff;
}

// SOFTMAX & CROSS ENTROPY

kernel void softmax(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant Params &p [[buffer(2)]], ROW) {
	uint c = p.u[0];
	x += row * c;
	out += row * c;
	float m = -INFINITY;
	for (uint j = lane; j < c; j += 32) m = max(m, x[j]);
	m = simd_max(m);
	float sum = 0;
	for (uint j = lane; j < c; j += 32) {
		float e = exp(x[j] - m);
		out[j] = e;
		sum += e;
	}
	float invSum = 1.0f / simd_sum(sum);
	for (uint j = lane; j < c; j += 32) out[j] *= invSum;
}

kernel void log_softmax(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant Params &p [[buffer(2)]], ROW) {
	uint c = p.u[0];
	x += row * c;
	out += row * c;
	float m = -INFINITY;
	for (uint j = lane; j < c; j += 32) m = max(m, x[j]);
	m = simd_max(m);
	float sum = 0;
	for (uint j = lane; j < c; j += 32) sum += exp(x[j] - m);
	float logSum = log(simd_sum(sum));
	for (uint j = lane; j < c; j += 32) out[j] = (x[j] - m) - logSum;
}

kernel void softmax_diff(device const float *y [[buffer(0)]], device const float *grad [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], ROW) {
	uint c = p.u[0];
	y += row * c;
	grad += row * c;
	out += row * c;
	float dot = 0;
	for (uint j = lane; j < c; j += 32) dot += y[j] * grad[j];
	dot = simd_sum(dot);
	for (uint j = lane; j < c; j += 32) out[j] = y[j] * (grad[j] - dot);
}

kernel void log_softmax_diff(device const float *y [[buffer(0)]], device const float *grad [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], ROW) {
	uint c = p.u[0];
	y += row * c;
	grad += row * c;
	out += row * c;
	float sum = 0;
	for (uint j = lane; j < c; j += 32) sum += grad[j];
	sum = simd_sum(sum);
	for (uint j = lane; j < c; j += 32) out[j] = grad[j] - exp(y[j]) * sum;
}

kernel void softmax_axis(device const float *x [[buffer(0)]], device float *out [[buffer(1)]],
		constant Params &p [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
	uint inner = p.u[0], n = p.u[1], base = at.y * n * inner + at.x;
	float m = -INFINITY;
	for (uint i = 0; i < n; i++) m = max(m, x[base + i * inner]);
	float sum = 0;
	for (uint i = 0; i < n; i++) sum += exp(x[base + i * inner] - m);
	if (p.u[2]) {
		float logSum = log(sum);
		for (uint i = 0; i < n; i++) out[base + i * inner] = (x[base + i * inner] - m) - logSum;
	} else {
		for (uint i = 0; i < n; i++) out[base + i * inner] = exp(x[base + i * inner] - m) / sum;
	}
}

kernel void softmax_diff_axis(device const float *y [[buffer(0)]], device const float *grad [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
	uint inner = p.u[0], n = p.u[1], base = at.y * n * inner + at.x;
	if (p.u[2]) {
		float sum = 0;
		for (uint i = 0; i < n; i++) sum += grad[base + i * inner];
		for (uint i = 0; i < n; i++) out[base + i * inner] = grad[base + i * inner] - exp(y[base + i * inner]) * sum;
	} else {
		float dot = 0;
		for (uint i = 0; i < n; i++) dot += y[base + i * inner] * grad[base + i * inner];
		for (uint i = 0; i < n; i++) out[base + i * inner] = y[base + i * inner] * (grad[base + i * inner] - dot);
	}
}

kernel void cross_entropy(device const float *logits [[buffer(0)]], device const uint *targets [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], ROW) {
	uint c = p.u[0];
	float smoothing = p.f[0];
	uint target = targets[row];
	if (target == 0xFFFFFFFFu) {
		if (lane == 0) out[row] = 0.0f;
		return;
	}
	logits += row * c;
	float m = -INFINITY;
	for (uint j = lane; j < c; j += 32) m = max(m, logits[j]);
	m = simd_max(m);
	float sum = 0;
	for (uint j = lane; j < c; j += 32) sum += exp(logits[j] - m);
	float logSum = log(simd_sum(sum));
	float smoothSum = 0;
	if (smoothing > 0) {
		for (uint j = lane; j < c; j += 32) smoothSum += logits[j] - m - logSum;
		smoothSum = simd_sum(smoothSum);
	}
	if (lane == 0) {
		float loss = -(1.0f - smoothing) * (logits[target] - m - logSum);
		if (smoothing > 0) loss -= smoothing * smoothSum / float(c);
		out[row] = loss;
	}
}

kernel void cross_entropy_diff(device const float *logits [[buffer(0)]], device const uint *targets [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], ROW) {
	uint c = p.u[0];
	float scale = p.f[0], smoothing = p.f[1];
	uint target = targets[row];
	logits += row * c;
	out += row * c;
	if (target == 0xFFFFFFFFu) {
		for (uint j = lane; j < c; j += 32) out[j] = 0.0f;
		return;
	}
	float m = -INFINITY;
	for (uint j = lane; j < c; j += 32) m = max(m, logits[j]);
	m = simd_max(m);
	float sum = 0;
	for (uint j = lane; j < c; j += 32) sum += exp(logits[j] - m);
	float logSum = log(simd_sum(sum));
	float smoothOff = smoothing / float(c);
	for (uint j = lane; j < c; j += 32) {
		float prob = exp(logits[j] - m - logSum);
		if (j == target) prob -= 1.0f - smoothing;
		out[j] = scale * (prob - smoothOff);
	}
}

// BUFFER OPS & SOLVERS

kernel void copy_buf(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
		constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	dst[i] = src[i];
}

kernel void add_inplace(device float *dst [[buffer(0)]], device const float *src [[buffer(1)]],
		constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	dst[i] += src[i];
}

kernel void zero_buf(device float *dst [[buffer(0)]], constant Params &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
	dst[i] = 0.0f;
}

kernel void scale_inplace(device float *dst [[buffer(0)]], constant Params &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
	dst[i] *= p.f[0];
}

// Reduces sum of squares of src[0..n) into partials[outOff..outOff+groups).
// u[0] = n, u[1] = groups, u[2] = outOff; RunRows with groups threadgroups.
kernel void sum_sq_partials(device const float *src [[buffer(0)]], device float *partials [[buffer(1)]],
		constant Params &p [[buffer(2)]], ROW) {
	uint n = p.u[0], groups = p.u[1], outOff = p.u[2];
	uint start = uint((ulong(row) * ulong(n)) / ulong(groups));
	uint end = uint((ulong(row + 1) * ulong(n)) / ulong(groups));
	float sum = 0.0f;
	for (uint i = start + lane; i < end; i += 32) {
		float v = src[i];
		sum += v * v;
	}
	sum = simd_sum(sum);
	if (lane == 0) partials[outOff + row] = sum;
}

// p.u[0] = flags (bit 0: l1, bit 1: l2, bit 2: batch > 1, bit 3: clip, bit 4: zero g)
// p.f = {decay, beta1, c1, beta2, c2, step, scale, eps, l1, l2, invBatch, clip}
kernel void adamw_step(device float *w [[buffer(0)]], device float *g [[buffer(1)]],
		device float *m [[buffer(2)]], device float *v [[buffer(3)]],
		constant Params &p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
	uint flags = p.u[0];
	float wi = w[i];
	float grad = g[i];
	if (flags & 1u) {
		if (wi > 0) grad += p.f[8];
		else if (wi < 0) grad -= p.f[8];
	}
	if (flags & 2u) grad += p.f[9] * wi;
	if (flags & 4u) grad *= p.f[10];
	if ((flags & 8u) && !isnan(grad)) grad = clamp(grad, -p.f[11], p.f[11]);

	float mi = p.f[1] * m[i] + p.f[2] * grad;
	float vi = p.f[3] * v[i] + p.f[4] * grad * grad;
	m[i] = mi;
	v[i] = vi;
	w[i] = wi * p.f[0] - p.f[5] * mi / (sqrt(vi) * p.f[6] + p.f[7]);
	if (flags & 16u) g[i] = 0.0f;
}

// CONVOLUTION. The kernels are compiled for the most important sizes, so that the loops can be unrolled.
// The grids have one dimension: with the sizes of small images, many threads of each SIMD group would have nothing to do.

constant uint KH [[function_constant(0)]];
constant uint KW [[function_constant(1)]];
constant uint SH [[function_constant(2)]];
constant uint SW [[function_constant(3)]];
constant uint DEPTHWISE [[function_constant(4)]]; // as many groups as input and output channels

struct Conv {
	uint n, ic, h, w, oc, oh, ow, kh, kw, groups;
	int padH, padW, strideH, strideW, dilationH, dilationW;
	uint bias, parts;
};

// Each thread computes an element of the output.
kernel void conv(device const float *im [[buffer(0)]], device const float *filter [[buffer(1)]], device const float *bias [[buffer(2)]],
		device float *out [[buffer(3)]], constant Conv &c [[buffer(4)]], uint id [[thread_position_in_grid]]) {
	uint3 at(id % c.ow, id / c.ow % c.oh, id / (c.ow * c.oh));
	uint n = at.z / c.oc, o = at.z % c.oc;
	uint gic = DEPTHWISE ? 1 : c.ic / c.groups, first = DEPTHWISE ? o : o / (c.oc / c.groups) * gic;
	im += (n * c.ic + first) * c.h * c.w;
	filter += o * gic * KH * KW;
	int y0 = int(at.y * SH) - c.padH, x0 = int(at.x * SW) - c.padW;
	float sum = c.bias ? bias[o] : 0;
	for (uint i = 0; i < gic; i++) {
		for (uint kr = 0; kr < KH; kr++) {
			int y = y0 + int(kr) * c.dilationH;
			if (y < 0 || y >= int(c.h)) continue;
			for (uint kc = 0; kc < KW; kc++) {
				int x = x0 + int(kc) * c.dilationW;
				if (x < 0 || x >= int(c.w)) continue;
				sum += im[(i * c.h + y) * c.w + x] * filter[(i * KH + kr) * KW + kc];
			}
		}
	}
	out[id] = sum;
}

// Each thread computes an element of the image.
kernel void conv_diff_image(device const float *filter [[buffer(0)]], device const float *grad [[buffer(1)]], device float *out [[buffer(2)]],
		constant Conv &c [[buffer(3)]], uint id [[thread_position_in_grid]]) {
	uint3 at(id % c.w, id / c.w % c.h, id / (c.w * c.h));
	uint n = at.z / c.ic, ch = at.z % c.ic;
	uint gic = DEPTHWISE ? 1 : c.ic / c.groups, goc = DEPTHWISE ? 1 : c.oc / c.groups, g = ch / gic;
	uint size = gic * KH * KW;
	grad += (n * c.oc + g * goc) * c.oh * c.ow;
	filter += g * goc * size + ch % gic * KH * KW;
	float sum = 0;
	for (uint kr = 0; kr < KH; kr++) {
		int y = int(at.y) + c.padH - int(kr) * c.dilationH;
		if (y < 0 || uint(y) % SH != 0 || uint(y) / SH >= c.oh) continue;
		y = uint(y) / SH;
		for (uint kc = 0; kc < KW; kc++) {
			int x = int(at.x) + c.padW - int(kc) * c.dilationW;
			if (x < 0 || uint(x) % SW != 0 || uint(x) / SW >= c.ow) continue;
			x = uint(x) / SW;
			for (uint o = 0; o < goc; o++) sum += grad[(o * c.oh + y) * c.ow + x] * filter[o * size + kr * KW + kc];
		}
	}
	out[id] = sum;
}

// Each thread computes an element of the filter, for a part of the sum. Each part has some of the rows of all samples.
kernel void conv_diff_filter(device const float *im [[buffer(0)]], device const float *grad [[buffer(1)]], device float *out [[buffer(2)]],
		constant Conv &c [[buffer(3)]], uint id [[thread_position_in_grid]]) {
	uint gic = DEPTHWISE ? 1 : c.ic / c.groups;
	uint3 at(id % (KH * KW), id / (KH * KW) % gic, id / (KH * KW * gic));
	uint o = at.z % c.oc, part = at.z / c.oc;
	uint ch = o / (c.oc / c.groups) * gic + at.y;
	int offY = int(at.x / KW) * c.dilationH - c.padH, offX = int(at.x % KW) * c.dilationW - c.padW;
	uint rows = c.n * c.oh;
	float sum = 0;
	for (uint r = part * rows / c.parts; r < (part + 1) * rows / c.parts; r++) {
		uint n = r / c.oh, oy = r % c.oh;
		int y = int(oy * SH) + offY;
		if (y < 0 || y >= int(c.h)) continue;
		device const float *src = im + ((n * c.ic + ch) * c.h + y) * c.w;
		device const float *g = grad + ((n * c.oc + o) * c.oh + oy) * c.ow;
		for (uint ox = 0; ox < c.ow; ox++) {
			int x = int(ox * SW) + offX;
			if (x >= 0 && x < int(c.w)) sum += src[x] * g[ox];
		}
	}
	out[id] = sum;
}

// If the patches don't overlap, a convolution is a product of matrices: a row for each patch, and one for each output channel.

kernel void image_to_patches(device const float *im [[buffer(0)]], device float *out [[buffer(1)]], constant Conv &c [[buffer(2)]],
		uint id [[thread_position_in_grid]]) {
	uint k = id % (c.ic * KH * KW), patch = id / (c.ic * KH * KW);
	uint x = patch % c.ow * KW + k % KW, y = patch / c.ow % c.oh * KH + k / KW % KH;
	uint n = patch / (c.ow * c.oh), ch = k / (KH * KW);
	out[id] = im[((n * c.ic + ch) * c.h + y) * c.w + x];
}

// Pixels that are in none of the patches become 0.
kernel void patches_to_image(device const float *patches [[buffer(0)]], device float *out [[buffer(1)]], constant Conv &c [[buffer(2)]],
		uint id [[thread_position_in_grid]]) {
	uint x = id % c.w, y = id / c.w % c.h, ch = id / (c.w * c.h) % c.ic, n = id / (c.w * c.h * c.ic);
	if (x / KW >= c.ow || y / KH >= c.oh) {
		out[id] = 0;
		return;
	}
	uint patch = (n * c.oh + y / KH) * c.ow + x / KW;
	out[id] = patches[((patch * c.ic + ch) * KH + y % KH) * KW + x % KW];
}

// General im2col for groups == 1: builds [N*oH*oW, iC*kH*kW] matrix for MPS GEMM.
kernel void im2col(device const float *im [[buffer(0)]], device float *cols [[buffer(1)]], constant Conv &c [[buffer(2)]],
		uint id [[thread_position_in_grid]]) {
	uint K = c.ic * KH * KW;
	uint k = id % K, row = id / K;
	uint kc = k % KW, kr = (k / KW) % KH, ch = k / (KH * KW);
	uint ox = row % c.ow, oy = (row / c.ow) % c.oh, bi = row / (c.ow * c.oh);
	int iy = int(oy * SH) - c.padH + int(kr) * c.dilationH;
	int ix = int(ox * SW) - c.padW + int(kc) * c.dilationW;
	if (iy < 0 || iy >= int(c.h) || ix < 0 || ix >= int(c.w)) {
		cols[id] = 0.0f;
		return;
	}
	cols[id] = im[((bi * c.ic + ch) * c.h + uint(iy)) * c.w + uint(ix)];
}

// General col2im (zero atomics): gathers [N*oH*oW, iC*kH*kW] gradient back into [N, iC, H, W].
kernel void col2im(device const float *cols [[buffer(0)]], device float *out [[buffer(1)]], constant Conv &c [[buffer(2)]],
		uint id [[thread_position_in_grid]]) {
	uint x = id % c.w, t = id / c.w;
	uint y = t % c.h; t /= c.h;
	uint ch = t % c.ic, bi = t / c.ic;
	uint K = c.ic * KH * KW;
	uint chBase = ch * KH * KW;
	float sum = 0.0f;
	for (uint kr = 0; kr < KH; kr++) {
		int oyNum = int(y) + c.padH - int(kr) * c.dilationH;
		if (oyNum < 0 || uint(oyNum) % SH != 0) continue;
		uint oy = uint(oyNum) / SH;
		if (oy >= c.oh) continue;
		uint rowBase = (bi * c.oh + oy) * c.ow;
		uint kRow = chBase + kr * KW;
		for (uint kc = 0; kc < KW; kc++) {
			int oxNum = int(x) + c.padW - int(kc) * c.dilationW;
			if (oxNum < 0 || uint(oxNum) % SW != 0) continue;
			uint ox = uint(oxNum) / SW;
			if (ox < c.ow) {
				sum += cols[(rowBase + ox) * K + kRow + kc];
			}
		}
	}
	out[id] = sum;
}

// Channel-last (BHWC) depthwise 2D convolution specialized on KH, KW, SH, SW.
// x: [N, H, W, C], filter: [C, 1, kH, kW], bias: [C], out: [N, oH, oW, C].
// u[0..12] = {n, h, w, c, oh, ow, kh, kw, padH, padW, strideH, strideW, hasBias}.
kernel void dwconv_bhwc(device const float *x [[buffer(0)]], device const float *filter [[buffer(1)]],
		device const float *bias [[buffer(2)]], device float *out [[buffer(3)]],
		constant Params &p [[buffer(4)]], uint id [[thread_position_in_grid]]) {
	uint h = p.u[1], w = p.u[2], c = p.u[3], oh = p.u[4], ow = p.u[5];
	int padH = int(p.u[8]), padW = int(p.u[9]);
	uint hasBias = p.u[12];

	uint ch = id % c;
	uint t = id / c;
	uint ox = t % ow;
	t /= ow;
	uint oy = t % oh;
	uint bi = t / oh;

	int y0 = int(oy * SH) - padH;
	int x0 = int(ox * SW) - padW;
	device const float *xBatch = x + bi * h * w * c;
	device const float *fCh = filter + ch * KH * KW;
	float sum = hasBias ? bias[ch] : 0.0f;
	for (uint ky = 0; ky < KH; ky++) {
		int iy = y0 + int(ky);
		if (iy < 0 || iy >= int(h)) continue;
		uint rowOff = uint(iy) * w * c + ch;
		uint fRow = ky * KW;
		for (uint kx = 0; kx < KW; kx++) {
			int ix = x0 + int(kx);
			if (ix >= 0 && ix < int(w)) {
				sum += xBatch[rowOff + uint(ix) * c] * fCh[fRow + kx];
			}
		}
	}
	out[id] = sum;
}

// Channel-last (BHWC) depthwise 2D conv input gradient specialized on KH, KW, SH, SW.
// grad: [N, oH, oW, C], filter: [C, 1, kH, kW], out: [N, H, W, C].
kernel void dwconv_bhwc_diff_input(device const float *grad [[buffer(0)]], device const float *filter [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], uint id [[thread_position_in_grid]]) {
	uint h = p.u[1], w = p.u[2], c = p.u[3], oh = p.u[4], ow = p.u[5];
	int padH = int(p.u[8]), padW = int(p.u[9]);

	uint ch = id % c;
	uint t = id / c;
	uint ix = t % w;
	t /= w;
	uint iy = t % h;
	uint bi = t / h;

	device const float *gBatch = grad + bi * oh * ow * c;
	device const float *fCh = filter + ch * KH * KW;
	float sum = 0.0f;
	for (uint ky = 0; ky < KH; ky++) {
		int oyNum = int(iy) + padH - int(ky);
		if (oyNum < 0 || (SH > 1 && uint(oyNum) % SH != 0)) continue;
		uint oy = (SH == 1) ? uint(oyNum) : (uint(oyNum) / SH);
		if (oy >= oh) continue;
		uint gRow = oy * ow * c + ch;
		uint fRow = ky * KW;
		for (uint kx = 0; kx < KW; kx++) {
			int oxNum = int(ix) + padW - int(kx);
			if (oxNum < 0 || (SW > 1 && uint(oxNum) % SW != 0)) continue;
			uint ox = (SW == 1) ? uint(oxNum) : (uint(oxNum) / SW);
			if (ox < ow) {
				sum += gBatch[gRow + ox * c] * fCh[fRow + kx];
			}
		}
	}
	out[id] = sum;
}

// Channel-last (BHWC) depthwise 2D conv filter gradient partitioned over N*oH.
// Thread id puts ch innermost so SIMD lanes coalesce across BHWC channels.
// x: [N, H, W, C], grad: [N, oH, oW, C], out: [parts, C, kH, kW].
// u[13] = parts.
kernel void dwconv_bhwc_diff_filter(device const float *x [[buffer(0)]], device const float *grad [[buffer(1)]],
		device float *out [[buffer(2)]], constant Params &p [[buffer(3)]], uint id [[thread_position_in_grid]]) {
	uint n = p.u[0], h = p.u[1], w = p.u[2], c = p.u[3], oh = p.u[4], ow = p.u[5];
	int padH = int(p.u[8]), padW = int(p.u[9]);
	uint parts = p.u[13];

	uint kSize = KH * KW;
	uint ch = id % c;
	uint rem = id / c;
	uint k = rem % kSize;
	uint part = rem / kSize;
	int offY = int(k / KW) - padH;
	int offX = int(k % KW) - padW;

	uint totalRows = n * oh;
	uint rStart = uint((ulong(part) * ulong(totalRows)) / ulong(parts));
	uint rEnd = uint((ulong(part + 1) * ulong(totalRows)) / ulong(parts));
	float sum = 0.0f;
	for (uint r = rStart; r < rEnd; r++) {
		uint bi = r / oh, oy = r % oh;
		int iy = int(oy * SH) + offY;
		if (iy < 0 || iy >= int(h)) continue;
		device const float *xRow = x + (bi * h + uint(iy)) * w * c + ch;
		device const float *gRow = grad + (bi * oh + oy) * ow * c + ch;
		for (uint ox = 0; ox < ow; ox++) {
			int ix = int(ox * SW) + offX;
			if (ix >= 0 && ix < int(w)) {
				sum += xRow[uint(ix) * c] * gRow[ox * c];
			}
		}
	}
	out[(part * c + ch) * kSize + k] = sum;
}
