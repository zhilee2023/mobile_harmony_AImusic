"""Exact signed W4A8 arithmetic on synthetic integer inputs."""
import numpy as np

def verify(a, w):
    packed = ((w[::2] & 15) | ((w[1::2] & 15) << 4)).astype(np.uint8)
    expanded = np.empty_like(w, dtype=np.int8)
    expanded[::2] = ((packed & 15).astype(np.int32) ^ 8) - 8
    expanded[1::2] = ((packed >> 4).astype(np.int32) ^ 8) - 8
    high = a >> 4
    low = (a & 15) - 8
    reference = a @ w
    unpacked = a @ expanded.astype(np.int32)
    split = 16 * (high @ w) + low @ w + 8 * w.sum(axis=0, dtype=np.int32)
    np.testing.assert_array_equal(unpacked, reference)
    np.testing.assert_array_equal(split, reference)
    print(reference.shape, "max abs error", np.max(abs(split-reference)), np.max(abs(unpacked-reference)))

a = np.arange(-128,128,dtype=np.int32)[:,None]
w = np.arange(-8,8,dtype=np.int32)[None,:]
verify(np.hstack([a,a*0]),np.vstack([w,w]))
rng = np.random.default_rng(42)
verify(rng.integers(-128,128,(16,1024),dtype=np.int32),
       rng.integers(-8,8,(1024,6144),dtype=np.int32))
