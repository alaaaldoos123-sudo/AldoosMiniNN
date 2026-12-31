import numpy as np

from .config import _GradMode
from .utils import as_array, as_tensor

class Tensor:

    __array_priority__ = 200

    def __init__(self, data, requires_grad: bool = False, dtype=np.float64):
        self.data = as_array(data, dtype=dtype)
        self.requires_grad = bool(requires_grad)
        self.grad = None
        self.creator = None

    @property
    def shape(self) -> tuple:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def is_leaf(self) -> bool:
        return self.creator is None

    def set_creator(self, func):
    
        self.creator = func

    def zero_grad(self):
        self.grad = None

    def detach(self):
        return Tensor(self.data.copy(), requires_grad=False, dtype=self.dtype)

    def item(self):
        return self.data.item()

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() لـ Tensor قياسي 0-D غير معرّف")
        return self.shape[0]

    def backward(self, grad=None, retain_graph: bool = False, create_graph: bool = False):
        if not self.requires_grad:
            raise RuntimeError("لا يمكن تنفيذ backward على Tensor لا يتتبّع التدرّجات (requires_grad=False)")
        
        if grad is None:
            if self.data.size != 1:
                raise ValueError("للـ Tensor غير القياسي يجب تمرير grad صراحةً بنفس الشكل")
            grad = Tensor(np.ones_like(self.data), requires_grad=False, dtype=self.dtype)
        else:
            grad = as_tensor(grad, requires_grad=False)
            if grad.shape != self.shape:
                raise ValueError(f"شكل grad {grad.shape} لا يطابق شكل Tensor {self.shape}")

        topo = []
        visited = set()
        stack = [(self, False)]

        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
                continue

            node_id = id(node)
            if node_id in visited:
                continue
            visited.add(node_id)

            stack.append((node, True))
            if node.creator is not None:
                for inp in node.creator.inputs:
                    if inp.requires_grad and id(inp) not in visited:
                        stack.append((inp, False))

        pending = {}
        for node in topo:
            if node.creator is not None:
                fid = id(node.creator)
                pending[fid] = pending.get(fid, 0) + 1

        grads = {id(self): grad}

        with _GradMode(create_graph):
            for node in reversed(topo):
                node_id = id(node)
                if node_id not in grads:
                    continue
                gy = grads[node_id]

                if node.creator is None:
                    if create_graph:
                        node.grad = gy if node.grad is None else node.grad + gy
                    else:
                        g_data = gy.data
                        if node.grad is None:
                            node.grad = np.array(g_data, dtype=node.dtype, copy=True)
                        else:
                            old = node.grad.data if isinstance(node.grad, Tensor) else node.grad
                            node.grad = np.array(old + g_data, dtype=node.dtype, copy=True)
                    grads.pop(node_id, None)
                    continue

                f = node.creator
                fid = id(f)
                pending[fid] -= 1
                if pending[fid] > 0:
                    continue

                output_specs = getattr(f, "_output_specs", None)
                gys = []
                for idx, out_ref in enumerate(f.outputs):
                    out = out_ref()
                    if out is not None and id(out) in grads:
                        gys.append(grads.pop(id(out)))
                    elif out is not None:
                        gys.append(Tensor(np.zeros_like(out.data), requires_grad=False, dtype=out.dtype))
                    elif output_specs is not None:
                        shape, dtype = output_specs[idx]
                        gys.append(Tensor(np.zeros(shape, dtype=dtype), requires_grad=False, dtype=dtype))
                    else:
                        gys.append(None)

                gxs = f.backward(*gys)
                if not isinstance(gxs, tuple):
                    gxs = (gxs,)

                if len(gxs) != len(f.inputs):
                    raise RuntimeError(
                        f"{f.__class__.__name__}.backward أرجعت {len(gxs)} تدرّجات لـ {len(f.inputs)} مدخلات"
                    )

                for inp, gx in zip(f.inputs, gxs):
                    if not inp.requires_grad or gx is None:
                        continue
                    gx = as_tensor(gx, requires_grad=False)
                    if gx.shape != inp.shape:
                        raise ValueError(
                            f"شكل التدرّج {gx.shape} من {f.__class__.__name__} لا يطابق المدخل {inp.shape}"
                        )
                    inp_id = id(inp)
                    if inp_id not in grads:
                        grads[inp_id] = gx
                    elif create_graph:
                        grads[inp_id] = grads[inp_id] + gx
                    else:
                        grads[inp_id] = Tensor(grads[inp_id].data + gx.data, requires_grad=False, dtype=inp.dtype)

                if not retain_graph and not create_graph:
                    for out_ref in f.outputs:
                        out = out_ref()
                        if out is not None:
                            out.creator = None
                    f.inputs = None
                    f.outputs = None
                    f._output_specs = None

    def __repr__(self) -> str:
        if self.creator is not None:
            return f"Tensor({self.data}, requires_grad={self.requires_grad}, creator={self.creator.__class__.__name__})"
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"
