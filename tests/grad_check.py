import numpy as np

from aldoos_mininn.autograd import Tensor, no_grad

def _clone_inputs(inputs):
    """إنشاء نسخ مستقلة من المدخلات مع الحفاظ على التشارك إن تكرّر نفس Tensor."""
    memo = {}
    cloned = []
    for x in inputs:
        if isinstance(x, Tensor):
            x_id = id(x)
            if x_id not in memo:
                memo[x_id] = Tensor(
                    x.data.copy(),
                    requires_grad=x.requires_grad,
                    dtype=x.dtype,
                )
            cloned.append(memo[x_id])
        else:
            cloned.append(x)
    return tuple(cloned), list(memo.values())

def numerical_grad(func, inputs, grad_out=None, eps: float = 1e-6):
    """حساب التدرّج العددي لكل Tensor فريد يتتبّع المشتقات بطريقة الفروق المركزية."""
    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)

    with no_grad():
        base_out = func(*inputs)
        if grad_out is None:
            grad_out = np.ones_like(base_out.data, dtype=np.float64)
        else:
            grad_out = np.asarray(grad_out, dtype=np.float64)

        grads = {}
        for inp in inputs:
            if not isinstance(inp, Tensor) or not inp.requires_grad:
                continue
            inp_id = id(inp)
            if inp_id in grads:
                continue

            g = np.zeros_like(inp.data, dtype=np.float64)
            for idx in np.ndindex(inp.shape):
                orig = inp.data[idx]
                try:
                    inp.data[idx] = orig + eps
                    y_plus = func(*inputs).data.copy()

                    inp.data[idx] = orig - eps
                    y_minus = func(*inputs).data.copy()
                finally:
                    inp.data[idx] = orig

                g[idx] = np.sum((y_plus - y_minus) * grad_out) / (2.0 * eps)

            grads[inp_id] = g

    return grads, grad_out

def grad_check(
    func,
    inputs,
    eps: float = 1e-6,
    atol: float = 1e-6,
    rtol: float = 1e-5,
    seed: int = 42,
) -> bool:
    """مقارنة التدرّج التحليلي من Autograd بالتدرّج العددي ورفع AssertionError عند الاختلاف."""
    single_input = not isinstance(inputs, (tuple, list))
    inputs_tuple = (inputs,) if single_input else tuple(inputs)

    cloned_inputs, unique_tensors = _clone_inputs(inputs_tuple)
    y = func(*cloned_inputs)
    if not isinstance(y, Tensor):
        raise TypeError("يجب أن تُرجع الدالة func كائن Tensor")

    if y.size == 1:
        g_out = np.ones_like(y.data, dtype=np.float64)
    else:
        rng = np.random.default_rng(seed)
        g_out = rng.normal(size=y.shape).astype(np.float64)

    if y.requires_grad:
        y.backward(g_out)

    num_grads, _ = numerical_grad(func, cloned_inputs, grad_out=g_out, eps=eps)

    for k, inp in enumerate(unique_tensors):
        if not inp.requires_grad:
            continue

        num_g = num_grads[id(inp)]
        ana_g = np.zeros_like(inp.data, dtype=np.float64) if inp.grad is None else np.asarray(inp.grad, dtype=np.float64)

        if ana_g.shape != num_g.shape:
            raise AssertionError(
                f"اختلاف شكل التدرّج للمدخل #{k}: التحليلي {ana_g.shape} مقابل العددي {num_g.shape}"
            )

        if not np.allclose(ana_g, num_g, atol=atol, rtol=rtol):
            diff = np.abs(ana_g - num_g)
            worst_idx = np.unravel_index(np.argmax(diff), diff.shape) if diff.size > 0 else ()
            max_err = float(diff[worst_idx]) if diff.size > 0 else 0.0
            raise AssertionError(
                f"فشل grad_check للمدخل #{k} (shape={inp.shape}) عند الفهرس {worst_idx}: "
                f"max_abs_err={max_err:.3e}, analytical={ana_g[worst_idx]:.8f}, "
                f"numerical={num_g[worst_idx]:.8f} (atol={atol}, rtol={rtol})"
            )

    return True
