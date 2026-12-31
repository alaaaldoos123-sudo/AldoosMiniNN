import numpy as np

from ..function import Function
from ..utils import as_tensor


class Reshape(Function):
    """إعادة تشكيل أبعاد المصفوفة بدون تغيير القيم أو عدد العناصر."""

    def __init__(self, shape: tuple):
        self.shape = tuple(shape)
        self.x_shape = None

    def forward(self, x):
        self.x_shape = x.shape
        return np.reshape(x, self.shape)

    def backward(self, gy):
        return Reshape(self.x_shape)(gy)


class Transpose(Function):
    """تبديل ترتيب محاور المصفوفة (يدعم المحاور السالبة والمصفوفات متعددة الأبعاد)."""

    def __init__(self, axes=None):
        self.axes = None if axes is None else tuple(axes)
        self._norm_axes = None

    def forward(self, x):
        y = np.transpose(x, self.axes)
        if self.axes is None:
            self._norm_axes = None
        else:
            # تطبيع المحاور السالبة لموجبة حتى تعمل np.argsort بشكل صحيح بالرجوع
            self._norm_axes = tuple(int(a) % x.ndim for a in self.axes)
        return y

    def backward(self, gy):
        if self._norm_axes is None:
            return Transpose(None)(gy)
        inv_axes = tuple(int(i) for i in np.argsort(self._norm_axes))
        return Transpose(inv_axes)(gy)


def reshape(x, *shape):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Reshape(shape)(x)


def transpose(x, *axes):
    if len(axes) == 0 or (len(axes) == 1 and axes[0] is None):
        norm = None
    elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
        norm = tuple(axes[0])
    else:
        norm = axes
    return Transpose(norm)(x)


def swapaxes(x, axis1: int, axis2: int):
    x = as_tensor(x, requires_grad=False)
    if not (-x.ndim <= axis1 < x.ndim) or not (-x.ndim <= axis2 < x.ndim):
        raise ValueError(f"المحاور ({axis1}, {axis2}) خارج حدود أبعاد المصفوفة ndim={x.ndim}")
    a1 = axis1 % x.ndim
    a2 = axis2 % x.ndim
    if a1 == a2:
        return x
    axes = list(range(x.ndim))
    axes[a1], axes[a2] = axes[a2], axes[a1]
    return transpose(x, tuple(axes))


def _unwrap_slices(slices):
    from ..tensor import Tensor

    if isinstance(slices, Tensor):
        if not (np.issubdtype(slices.dtype, np.integer) or np.issubdtype(slices.dtype, np.bool_)):
            raise IndexError(
                f"لا يمكن الفهرسة باستخدام Tensor بنوع {slices.dtype}؛ استخدم أعداداً صحيحة أو قيم منطقية"
            )
        return slices.data
    if isinstance(slices, tuple):
        return tuple(_unwrap_slices(s) for s in slices)
    return slices


class GetItem(Function):
    """الفهرسة والتقطيع (يدعم الشرائح، المحاور السالبة، Ellipsis، None، والفهرسة المتكررة/المنطقية)."""

    def __init__(self, slices):
        self.slices = _unwrap_slices(slices)
        self.x_shape = None
        self.x_dtype = None

    def forward(self, x):
        self.x_shape = x.shape
        self.x_dtype = x.dtype
        return x[self.slices]

    def backward(self, gy):
        return GetItemGrad(self.slices, self.x_shape, self.x_dtype)(gy)


class GetItemGrad(Function):
    """العملية العكسية للفهرسة باستخدام np.add.at لتراكم الفهارس المتكررة ودعم المشتقات العليا."""

    def __init__(self, slices, in_shape: tuple, in_dtype=np.float64):
        self.slices = slices
        self.in_shape = tuple(in_shape)
        self.in_dtype = np.dtype(in_dtype)

    def forward(self, gy):
        gx = np.zeros(self.in_shape, dtype=self.in_dtype)
        np.add.at(gx, self.slices, gy)
        return gx

    def backward(self, ggx):
        return get_item(ggx, self.slices)


class Concat(Function):
    """دمج عدة مصفوفات على محور محدد."""

    def __init__(self, axis: int = 0):
        self.axis = int(axis)
        self._norm_axis = None
        self._split_indices = None

    def forward(self, *xs):
        y = np.concatenate(xs, axis=self.axis)
        self._norm_axis = self.axis % y.ndim
        sizes = [x.shape[self._norm_axis] for x in xs]
        self._split_indices = [int(i) for i in np.cumsum(sizes[:-1])]
        return y

    def backward(self, gy):
        if len(self.inputs) == 1:
            return gy
        prefix = (slice(None),) * self._norm_axis
        bounds = [0] + self._split_indices + [gy.shape[self._norm_axis]]
        return tuple(
            get_item(gy, prefix + (slice(start, end),))
            for start, end in zip(bounds[:-1], bounds[1:])
        )


def get_item(x, slices):
    return GetItem(slices)(x)


def squeeze(x, axis=None):
    x = as_tensor(x, requires_grad=False)
    target_shape = np.squeeze(x.data, axis=axis).shape
    return reshape(x, target_shape)


def unsqueeze(x, axis: int):
    x = as_tensor(x, requires_grad=False)
    out_ndim = x.ndim + 1
    if not (-out_ndim <= axis < out_ndim):
        raise ValueError(f"المحور axis={axis} خارج حدود البعد المتوقع out_ndim={out_ndim}")
    norm_axis = axis % out_ndim
    target_shape = x.shape[:norm_axis] + (1,) + x.shape[norm_axis:]
    return reshape(x, target_shape)


def concat(tensors, axis: int = 0):
    if not isinstance(tensors, (tuple, list)) or len(tensors) == 0:
        raise ValueError("يجب تمرير قائمة أو tuple غير فارغة من كائنات Tensor إلى concat")
    return Concat(axis=axis)(*tensors)


def stack(tensors, axis: int = 0):
    if not isinstance(tensors, (tuple, list)) or len(tensors) == 0:
        raise ValueError("يجب تمرير قائمة أو tuple غير فارغة من كائنات Tensor إلى stack")
    tensors = [as_tensor(t, requires_grad=False) for t in tensors]
    base_shape = tensors[0].shape
    for t in tensors[1:]:
        if t.shape != base_shape:
            raise ValueError(
                f"يجب أن تتطابق أشكال جميع المدخلات في stack: {base_shape} مقابل {t.shape}"
            )
    out_ndim = tensors[0].ndim + 1
    if not (-out_ndim <= axis < out_ndim):
        raise ValueError(f"المحور axis={axis} خارج حدود البعد المتوقع out_ndim={out_ndim}")
    norm_axis = axis % out_ndim
    expanded = [unsqueeze(t, norm_axis) for t in tensors]
    return concat(expanded, axis=norm_axis)
