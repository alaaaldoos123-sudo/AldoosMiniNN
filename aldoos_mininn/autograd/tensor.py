import numpy as np


class Tensor:
    def __init__(self, data, requires_grad=True):
        # تحويل أي رقم أو قائمة إلى مصفوفة NumPy
        if not isinstance(data, np.ndarray):
            data = np.array(data, dtype=np.float32)

        self.data = data
        self.requires_grad = requires_grad
        self.grad = None
        self.creator = None

    def set_creator(self, func):
        self.creator = func

    def backward(self):
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = np.ones_like(self.data)
        if self.creator is None:
            return
        self.creator.backward(self.grad)

    def __repr__(self):
        return f"Tensor({self.data}, grad={self.grad})"