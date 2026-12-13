"""Custom Triton kernels used by the FP8 ONNX runner."""
import torch
import triton
import triton.language as tl


@triton.jit
def _bmm(A, B, C, M: tl.constexpr, N, K,
         ah, am, ak, bh, bk, bn, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    h = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for chunk in range(tl.cdiv(K, BK)):
        pos = chunk * BK + k
        a = tl.load(A + h*ah + m[:, None]*am + pos[None, :]*ak,
                    (m[:, None] < M) & (pos[None, :] < K), 0.0)
        b = tl.load(B + h*bh + pos[:, None]*bk + n[None, :]*bn,
                    (pos[:, None] < K) & (n[None, :] < N), 0.0)
        acc = tl.dot(a, b, acc)
    tl.store(C + (h*M + m[:, None])*N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def bmm(a, b):
    """Multiply FP8 [batch, heads, M, K] and [batch, heads, K, N]."""
    batch, heads, m, k = a.shape
    n = b.shape[-1]
    a = a.flatten(0, 1)
    b = b.flatten(0, 1)
    out = torch.empty((batch, heads, m, n), device=a.device, dtype=torch.float32)
    with torch.cuda.device(a.device):
        _bmm[(triton.cdiv(m, 16), triton.cdiv(n, 32), batch*heads)](
            a, b, out, m, n, k, *a.stride(), *b.stride(), 16, 32, 32)
    return out


@triton.jit
def _quantize(X, Q, S, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(X + row * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(value), 0) / 448.0, 1.0e-12)
    tl.store(Q + row * WIDTH + col, (value / scale).to(tl.float8e4nv), col < WIDTH)
    tl.store(S + row, scale)


def quantize_rows(x):
    x = x.contiguous()
    width = x.shape[-1]
    output = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    _quantize[(x.numel() // width,)](x, output, scales, width, triton.next_power_of_2(width))
    return output, scales


@triton.jit
def _rmsnorm(X, W, Y, WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(X + row * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    weight = tl.load(W + col, col < WIDTH, 0).to(tl.float32)
    variance = tl.sum(value * value, 0) / WIDTH
    output = (value * tl.rsqrt(variance + EPS)).to(tl.float16).to(tl.float32) * weight
    tl.store(Y + row * WIDTH + col, output, col < WIDTH)


def rmsnorm(x, weight, epsilon):
    x = x.contiguous()
    width = x.shape[-1]
    output = torch.empty_like(x)
    _rmsnorm[(x.numel() // width,)](
        x, weight, output, width, epsilon, triton.next_power_of_2(width)
    )
    return output


@triton.jit
def _rescale_quantize(A, AS, AW, B, BS, BW, Q, S,
                      WIDTH: tl.constexpr, GATED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    x = tl.load(A + offset, col < WIDTH, 0).to(tl.float32)
    x *= tl.load(AS + row) * tl.load(AW + col, col < WIDTH, 0)
    if GATED:
        y = tl.load(B + offset, col < WIDTH, 0).to(tl.float32)
        y *= tl.load(BS + row) * tl.load(BW + col, col < WIDTH, 0)
        x = (x * tl.sigmoid(x)) * y
    scale = tl.maximum(tl.max(tl.abs(x), 0) / 448.0, 1.0e-12)
    tl.store(Q + offset, (x / scale).to(tl.float8e4nv), col < WIDTH)
    tl.store(S + row, scale)


def rescale_quantize(first, second=None):
    accumulator, activation_scale, weight_scale = first
    width = accumulator.shape[-1]
    output = torch.empty(accumulator.shape, device=accumulator.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((*accumulator.shape[:-1], 1), device=accumulator.device, dtype=torch.float32)
    operands = second if second is not None else first
    _rescale_quantize[(accumulator.numel() // width,)](
        *first, *operands, output, scales, width, second is not None,
        triton.next_power_of_2(width),
    )
    return output, scales
