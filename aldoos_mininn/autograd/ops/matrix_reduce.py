import numpy as np

from ..function import Function
from ..utils import as_tensor
from .arithmetic import _sum_to_if_needed, broadcast_to, div
from .shape import reshape, swapaxes


class MatMul(Function):
    """ضرب المصفوفات (يدعم 2D والدفعات 3D/4D والـ Broadcasting والمتجهات 1D)."""

    def forward(self, a, b):
        return np.matmul(a, b)

    def backward(self, gy):
        a, b = self.inputs

        # متجه @ متجه -> ناتج عددي (Dot Product)
        if a.ndim == 1 and b.ndim == 1:
            return gy * b, gy * a

        # إذا كان أحد الطرفين 1D نضيف له بُعداً مؤقتاً بحجم 1 لتوحيد القاعدة
        if a.ndim == 1:
            a_2d = reshape(a, (1, a.shape[0]))
            gy_exp = reshape(gy, gy.shape[:-1] + (1, gy.shape[-1]))
            ga = matmul(gy_exp, swapaxes(b, -2, -1))
            gb = matmul(swapaxes(a_2d, -2, -1), gy_exp)
            ga = reshape(_sum_to_if_needed(ga, a_2d.shape), a.shape)
            gb = _sum_to_if_needed(gb, b.shape)
            return ga, gb

        if b.ndim == 1:
            b_2d = reshape(b, (b.shape[0], 1))
            gy_exp = reshape(gy, gy.shape + (1,))
            ga = matmul(gy_exp, swapaxes(b_2d, -2, -1))
            gb = matmul(swapaxes(a, -2, -1), gy_exp)
            ga = _sum_to_if_needed(ga, a.shape)
            gb = reshape(_sum_to_if_needed(gb, b_2d.shape), b.shape)
            return ga, gb

        # الحالة الأساسية: 2D أو دفعات متعددة الأبعاد (..., M, K) @ (..., K, N)
        ga = matmul(gy, swapaxes(b, -2, -1))
        gb = matmul(swapaxes(a, -2, -1), gy)
        return _sum_to_if_needed(ga, a.shape), _sum_to_if_needed(gb, b.shape)


class Sum(Function):
    """جمع عناصر المصفوفة على محور واحد أو عدة محاور أو كلها."""

    def __init__(self, axis=None, keepdims: bool = False):
        self.axis = axis
        self.keepdims = bool(keepdims)
        self.x_shape = None
        self._norm_axes = None

    def forward(self, x):
        # ننفّذ np.sum أولاً حتى تتحقّق NumPy من صحة axis (وتصطاد التكرار أو الخروج عن الحدود)
        y = np.sum(x, axis=self.axis, keepdims=self.keepdims)
        self.x_shape = x.shape

        if self.axis is None:
            self._norm_axes = None
        else:
            axes = (
                (self.axis,)
                if isinstance(self.axis, (int, np.integer))
                else tuple(self.axis)
            )
            self._norm_axes = tuple(int(a) % x.ndim for a in axes)
        return y

    def backward(self, gy):
        if gy.shape == self.x_shape:
            return gy

        # إذا لم نحفظ الأبعاد وكان لدينا محاور محددة، نعيد الواحدات في مواقعها قبل البث
        if not self.keepdims and self._norm_axes is not None:
            kept_shape = list(self.x_shape)
            for ax in self._norm_axes:
                kept_shape[ax] = 1
            gy = reshape(gy, tuple(kept_shape))

        return broadcast_to(gy, self.x_shape)


def matmul(a, b):
    return MatMul()(a, b)


def sum_(x, axis=None, keepdims: bool = False):
    return Sum(axis=axis, keepdims=keepdims)(x)


def mean(x, axis=None, keepdims: bool = False):
    x = as_tensor(x, requires_grad=False)
    s = sum_(x, axis=axis, keepdims=keepdims)
    if s.size == 0:
        return s
    count = x.size // s.size
    return div(s, float(count))
