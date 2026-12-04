"""FP16 matrix-product distance screening with FP32 accumulation."""

import numpy as np


class GemmScreen:
    def __init__(self, cp, x, centers):
        from cupy_backends.cuda.libs import cublas

        self.cp = cp
        self.blas = cublas
        self.dim = x.shape[1]
        self.k = len(centers)
        self.x, self.xnorm, self.xerr = self._convert(x)
        self.c, cnorm, cerr = self._convert(centers)
        self.cnorm = cnorm.astype(cp.float32)
        self.c_radius = cp.sqrt(cnorm.max())
        self.c_error = cerr.max()
        self.alpha = np.array(-2.0, dtype=np.float32)
        self.beta = np.array(0.0, dtype=np.float32)

    def _convert(self, a):
        cp = self.cp
        half = cp.empty(a.shape, dtype=cp.float16)
        norm = cp.empty(len(a), dtype=cp.float64)
        error = cp.empty_like(norm)
        # Bound temporary storage independently of input row count.
        for first in range(0, len(a), 65536):
            last = min(len(a), first+65536)
            v = a[first:last]
            h = v.astype(cp.float16)
            # Do not rely on preservation of FP16 subnormals in GEMM.
            h = cp.where(cp.abs(h) < np.float16(2**-14), np.float16(0), h)
            half[first:last] = h
            q = h.astype(cp.float64)
            norm[first:last] = cp.sum(q*q, axis=1)
            delta = v-q
            error[first:last] = cp.sqrt(cp.sum(delta*delta, axis=1))
        return half, norm, error

    def tile(self, first, last):
        cp, blas = self.cp, self.blas
        rows = last-first
        raw = cp.empty((rows, self.k), dtype=cp.float32)
        handle = cp.cuda.device.get_cublas_handle()
        pointer_mode = blas.getPointerMode(handle)
        math_mode = blas.getMathMode(handle)
        try:
            blas.setPointerMode(handle, blas.CUBLAS_POINTER_MODE_HOST)
            blas.setMathMode(handle, blas.CUBLAS_DEFAULT_MATH)
            # Row-major output is column-major (centers x queries).
            # CUDA_R_16F=2, CUDA_R_32F=0 (cudaDataType).
            blas.gemmEx(
                handle, blas.CUBLAS_OP_T, blas.CUBLAS_OP_N,
                self.k, rows, self.dim,
                self.alpha.ctypes.data, self.c.data.ptr, 2, self.dim,
                self.x[first:last].data.ptr, 2, self.dim,
                self.beta.ctypes.data, raw.data.ptr, 0, self.k,
                blas.CUBLAS_COMPUTE_32F, blas.CUBLAS_GEMM_DEFAULT,
            )
        finally:
            blas.setMathMode(handle, math_mode)
            blas.setPointerMode(handle, pointer_mode)
        raw += self.xnorm[first:last].astype(cp.float32)[:, None]
        raw += self.cnorm[None, :]
        # Squared distance of rounded inputs, using a norm-based absolute
        # error estimate even when norm/dot cancellation is severe.
        radius = cp.sqrt(self.xnorm[first:last])+self.c_radius
        error = self.xerr[first:last]+self.c_error
        # FP16 products are exact in FP32; account for accumulation,
        # norm conversion, final additions and FP64 reference arithmetic.
        # Deliberately allow more than the standard sequential gamma bound.
        gamma = 8*np.finfo(np.float32).eps*(self.dim+8)
        rounding = gamma/(1-gamma)*radius*radius + 1e-30
        envelope = 2*(rounding + 2*radius*error + error*error)
        return raw, envelope
