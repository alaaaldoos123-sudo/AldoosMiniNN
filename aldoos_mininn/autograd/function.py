import weakref

import numpy as np

from .config import Config
from .utils import as_tensor

class Function:

    def __call__(self, *inputs):
        if getattr(self, "_used", False):
            raise RuntimeError(
                f"لا يمكن إعادة استخدام نفس كائن {self.__class__.__name__} أكثر من مرة؛ أنشئ نسخة جديدة لكل عملية"
            )
        self._used = True

        inputs = [as_tensor(x, requires_grad=False) for x in inputs]

        xs = [x.data for x in inputs]

        ys = self.forward(*xs)
        if not isinstance(ys, tuple):
            ys = (ys,)

        requires_grad = Config.enable_backprop and any(x.requires_grad for x in inputs)

        from .tensor import Tensor

        outputs = [
            Tensor(
                y,
                requires_grad=requires_grad,
                dtype=(
                    y.dtype
                    if isinstance(y, (np.ndarray, np.generic)) and np.issubdtype(y.dtype, np.floating)
                    else np.float64
                ),
            )
            for y in ys
        ]

        if requires_grad:
            self.inputs = inputs
            self.outputs = [weakref.ref(output) for output in outputs]
            self._output_specs = [(output.shape, output.dtype) for output in outputs]
            for output in outputs:
                output.set_creator(self)

        return tuple(outputs) if len(outputs) > 1 else outputs[0]

    def forward(self, *xs):
        raise NotImplementedError("يجب تعريف forward داخل الكلاس الفرعي")

    def backward(self, *gys):
        raise NotImplementedError("يجب تعريف backward داخل الكلاس الفرعي")
