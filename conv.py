import numpy as np
import torch
import time

# different dimensions for different frameworks
# the dimensions determine the memory layout, since we matrix multiply over the last dimension of the first tensor
# and the first dimension of the second tensor, certain layouts can be very inefficient computationally

# inputs / input_gradients/errors
#BCWH
# [batch, in_channel, width, height}

# in general: filters project input dimensions to output dimension, the same as in MLPs/fully connected layers
# [out_channels, in_channels, k, k]

batch = b = 1
in_channels = inc = 8
out_channels = outc = 16
height = h = 32
widht = w = 32
k = 3

inp = np.random.randn(b, inc, w, h)
err = np.random.randn(b, outc, w, h)
f = np.random.randn(outc, inc, k, k)

# ----- PYTORCH BASELINE -----

# pytorch performance and correctness baseline
t0 = time.time()
baseline = torch.nn.functional.conv2d(torch.tensor(inp), torch.tensor(f))
print("pytorch", time.time() -t0)

# ----- EINSUM IMPLEMENTATION -----

# einsum examples. einsum, or Einstein sum notation, can help us write convolutions
# that are automatically rearranged into efficient forms that ensure correctness
# (input1), (input2) -> output
# bh, oh -> bo
t0 = time.time()
# sliding_window_view is an optimized function where the slide the filter over the inputs across dimensions (2 and 3 in this case)
# to compute the kernels. The inputs are replicated such that we can do a matrix multiplication over kernels in input and weight space
inp_matmul = np.lib.stride_tricks.sliding_window_view(inp, (3, 3), axis=(2, 3))
# biwhxy, oixy -> bowh
out_torch = np.einsum("biwhxy, oixy -> bowh", inp_matmul, f, optimize=True)
print("einsum numpy", time.time() -t0)
# Testing if our pytorch and einsum implementation yield the same outputs
np.testing.assert_allclose(baseline.numpy(), out_torch)

# example gradient calulation very easy with einsum: 1. calculate the loss/error, 2. pass the error backwards by transposing the filter
err_matmul = np.lib.stride_tricks.sliding_window_view(err, (3, 3), axis=(2, 3))
grad = np.einsum("bowhxy, oixy -> biwh", inp_matmul, f, optimize=True)

# ----- FULL NUMPY IMPLEMENTATION -----

# we need to transform the inputs into a matrix multiplication shape
# it can be helpful to first think about how we need to arrange dimensions to support 2-dimensional matrix multiplication

# dimensions needed for matmul
# bwh(x*y*i)
# (bwh)(x*y*i)
# (ixy)o
#numpy: bwho
#torch: bowh

t0 = time.time()
inp_matmul = np.lib.stride_tricks.sliding_window_view(inp, (3, 3), axis=(2, 3))
# we can use different transpose dimensions before the reshape, but they need to be consistent in input and output,
# otherwise the shape is correct, but the output values are wrong
inp_matmul_T = np.transpose(inp_matmul, axes=(0, 2, 3, 1, 4, 5))
reshaped_inp = inp_matmul_T.reshape(b* w-2* h-2, 3*3*inc)
f = f.reshape(outc, k*k*inc)

out_np = np.matmul(reshaped_inp, f.T)
out_np = out_np.reshape(b, w-2, h-2, outc)
out_np = np.transpose(out_np, axes=(0, 3, 1, 2))
print('numpy no einsum', time.time() - t0)

# Testing if our numpy and einsum implementation yield the same outputs
np.testing.assert_allclose(baseline.numpy(), out_np)
