import numpy as np

from ..function import Function
from ..utils import sum_to


class BroadcastTo(Function):
    """توسيع شكل المصفوفة وفق قواعد الـ Broadcasting كعملية قابلة للاشتقاق."""

    def __init__(self, shape: tuple):
        self.shape = tuple(shape)
        self.x_shape = None

    def forward(self, x):
        self.x_shape = x.shape
        return np.broadcast_to(x, self.shape).copy()

    def backward(self, gy):
        return SumTo(self.x_shape)(gy)


class SumTo(Function):
    """عكس الـ Broadcasting كعملية قابلة للاشتقاق (مهم لـ create_graph=True)."""

    def __init__(self, shape: tuple):
        self.shape = tuple(shape)
        self.x_shape = None

    def forward(self, x):
        self.x_shape = x.shape
        return sum_to(x, self.shape)

    def backward(self, gy):
        return BroadcastTo(self.x_shape)(gy)


def _sum_to_if_needed(g, target_shape: tuple):
    """استدعاء SumTo فقط عند اختلاف الشكل لتجنّب إضافة عقد بلا حاجة."""
    if g.shape == target_shape:
        return g
    return SumTo(target_shape)(g)


class Add(Function):
    def forward(self, a, b):
        return a + b

    def backward(self, gy):
        a, b = self.inputs
        return _sum_to_if_needed(gy, a.shape), _sum_to_if_needed(gy, b.shape)


class Sub(Function):
    def forward(self, a, b):
        return a - b

    def backward(self, gy):
        a, b = self.inputs
        return _sum_to_if_needed(gy, a.shape), _sum_to_if_needed(-gy, b.shape)


class Neg(Function):
    def forward(self, a):
        return -a

    def backward(self, gy):
        return -gy


class Pos(Function):
    def forward(self, a):
        return a.copy()

    def backward(self, gy):
        return gy


class Mul(Function):
    def forward(self, a, b):
        return a * b

    def backward(self, gy):
        a, b = self.inputs
        return (
            _sum_to_if_needed(gy * b, a.shape),
            _sum_to_if_needed(gy * a, b.shape),
        )


class Div(Function):
    def forward(self, a, b):
        return a / b

    def backward(self, gy):
        a, b = self.inputs
        ga = gy / b
        gb = -gy * a / (b ** 2)
        return _sum_to_if_needed(ga, a.shape), _sum_to_if_needed(gb, b.shape)


class Pow(Function):
    def __init__(self, c: float):
        self.c = c

    def forward(self, a):
        return a ** self.c

    def backward(self, gy):
        a = self.inputs[0]
        if self.c == 0:
            from ..tensor import Tensor

            return Tensor(np.zeros_like(a.data), requires_grad=False, dtype=a.dtype)
        return gy * self.c * (a ** (self.c - 1))


class Exp(Function):
    def forward(self, a):
        return np.exp(a)

    def backward(self, gy):
        y = self.outputs[0]()
        return gy * y


class Log(Function):
    def forward(self, a):
        return np.log(a)

    def backward(self, gy):
        a = self.inputs[0]
        return gy / a


class Sin(Function):
    def forward(self, a):
        return np.sin(a)

    def backward(self, gy):
        a = self.inputs[0]
        return gy * cos(a)


class Cos(Function):
    def forward(self, a):
        return np.cos(a)

    def backward(self, gy):
        a = self.inputs[0]
        return -gy * sin(a)


class Sqrt(Function):
    def forward(self, a):
        return np.sqrt(a)

    def backward(self, gy):
        y = self.outputs[0]()
        return gy / (2.0 * y)


# دوال واجهة نظيفة للاستخدام المباشر وربط المعاملات
def broadcast_to(x, shape: tuple):
    return BroadcastTo(shape)(x)


def sum_to_op(x, shape: tuple):
    return SumTo(shape)(x)


def add(a, b):
    return Add()(a, b)


def sub(a, b):
    return Sub()(a, b)


def neg(a):
    return Neg()(a)


def pos(a):
    return Pos()(a)


def mul(a, b):
    return Mul()(a, b)


def div(a, b):
    return Div()(a, b)


def pow_(a, c):
    if not isinstance(c, (int, float, np.number)):
        raise TypeError("Pow يدعم حالياً الأس العددي الثابت (int/float) فقط")
    return Pow(float(c))(a)


def exp(a):
    return Exp()(a)


def log(a):
    return Log()(a)


def sin(a):
    return Sin()(a)


def cos(a):
    return Cos()(a)


def sqrt(a):
    return Sqrt()(a)
