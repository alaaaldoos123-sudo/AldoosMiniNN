from . import ops
from .config import Config, no_grad
from .function import Function
from .tensor import Tensor


def _setup_tensor_ops():
    """ربط المعاملات وتوابع الشكل والاختزال بكلاس Tensor بعد اكتمال التحميل."""
    Tensor.__add__ = ops.add
    Tensor.__radd__ = lambda self, other: ops.add(other, self)
    Tensor.__sub__ = ops.sub
    Tensor.__rsub__ = lambda self, other: ops.sub(other, self)
    Tensor.__mul__ = ops.mul
    Tensor.__rmul__ = lambda self, other: ops.mul(other, self)
    Tensor.__truediv__ = ops.div
    Tensor.__rtruediv__ = lambda self, other: ops.div(other, self)
    Tensor.__pow__ = ops.pow_
    Tensor.__neg__ = ops.neg
    Tensor.__pos__ = ops.pos
    Tensor.__matmul__ = ops.matmul
    Tensor.__rmatmul__ = lambda self, other: ops.matmul(other, self)
    Tensor.__getitem__ = ops.get_item

    Tensor.reshape = ops.reshape
    Tensor.transpose = ops.transpose
    Tensor.T = property(lambda self: ops.transpose(self))
    Tensor.squeeze = ops.squeeze
    Tensor.unsqueeze = ops.unsqueeze
    Tensor.sum = ops.sum_
    Tensor.mean = ops.mean


_setup_tensor_ops()

__all__ = ["Config", "Function", "Tensor", "no_grad", "ops"]
