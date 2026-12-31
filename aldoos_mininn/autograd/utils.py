import numpy as np


def as_array(x, dtype=np.float64) -> np.ndarray:
    return np.asarray(x, dtype=dtype)


def as_tensor(x, requires_grad: bool = False):
    from .tensor import Tensor 

    if isinstance(x, Tensor):
        return x
    return Tensor(x, requires_grad=requires_grad)


def sum_to(x: np.ndarray, shape: tuple) -> np.ndarray:
    """عكس الـ Broadcasting: جمع محاور المصفوفة x لتطابق الشكل shape."""
    x = np.asarray(x)
    if x.shape == shape:
        return x

    ndim = len(shape)
    if x.ndim < ndim:
        raise ValueError(f"لا يمكن تقليص الشكل {x.shape} إلى {shape}")

    lead = x.ndim - ndim
    lead_axis = tuple(range(lead))

    axis = tuple(i + lead for i, sx in enumerate(shape) if sx == 1)

    y = x.sum(axis=lead_axis + axis, keepdims=True)
    if lead > 0:
        y = y.squeeze(axis=lead_axis)

    if y.shape != shape:
        raise ValueError(f"الشكل {x.shape} غير متوافق مع البث إلى {shape}")

    return y
