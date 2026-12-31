import gc
import unittest
import numpy as np

import aldoos_mininn
from aldoos_mininn.autograd import Config, Function, Tensor, no_grad, ops
from aldoos_mininn.autograd.utils import as_array, as_tensor, sum_to
from tests.grad_check import grad_check


class _Split2(Function):
    """عملية مساعدة بمخرجين لاختبار عدّاد pending في backward()."""

    def __init__(self, split_idx: int):
        self.split_idx = split_idx
        self.x_len = None

    def forward(self, x):
        self.x_len = x.shape[0]
        return x[: self.split_idx].copy(), x[self.split_idx :].copy()

    def backward(self, g1, g2):
        # دمج تدرّجي المخرجين في متجه واحد بنفس طول المدخل
        from aldoos_mininn.autograd.tensor import Tensor as _Tensor

        out = np.concatenate([g1.data, g2.data], axis=0)
        return _Tensor(out, requires_grad=False, dtype=g1.dtype)


class TestAutograd(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(123)
        Config.enable_backprop = True

    def test_config_and_no_grad(self):
        self.assertTrue(Config.enable_backprop)
        x = Tensor([1.0, 2.0], requires_grad=True)

        with no_grad():
            self.assertFalse(Config.enable_backprop)
            y = x * 2.0 + 1.0
            self.assertFalse(y.requires_grad)
            self.assertIsNone(y.creator)

            with no_grad():
                self.assertFalse(Config.enable_backprop)
            self.assertFalse(Config.enable_backprop)

        self.assertTrue(Config.enable_backprop)

        # التأكّد من عودة Config حتى عند حدوث استثناء
        with self.assertRaises(RuntimeError):
            with no_grad():
                raise RuntimeError("boom")
        self.assertTrue(Config.enable_backprop)

    def test_utils_and_sum_to(self):
        arr = as_array(5)
        self.assertIsInstance(arr, np.ndarray)
        self.assertEqual(arr.dtype, np.float64)

        x = Tensor(3.0, requires_grad=True)
        self.assertIs(as_tensor(x), x)
        self.assertFalse(as_tensor(5).requires_grad)

        self.assertEqual(sum_to(np.ones((3, 4)), (4,)).shape, (4,))
        self.assertEqual(sum_to(np.ones((3, 4)), (3, 1)).shape, (3, 1))
        self.assertEqual(sum_to(np.ones((2, 3, 4)), (1, 4)).shape, (1, 4))
        self.assertEqual(sum_to(np.ones((2, 3)), ()).shape, ())

        with self.assertRaises(ValueError):
            sum_to(np.ones((3, 4)), (3, 5))
        with self.assertRaises(ValueError):
            sum_to(np.ones((3,)), (2, 3))

    def test_tensor_properties_and_helpers(self):
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        self.assertEqual(x.shape, (2, 3))
        self.assertEqual(x.ndim, 2)
        self.assertEqual(x.size, 6)
        self.assertEqual(x.dtype, np.float64)
        self.assertTrue(x.is_leaf)

        d = x.detach()
        self.assertFalse(d.requires_grad)
        self.assertIsNone(d.creator)
        d.data[0, 0] = 999.0
        self.assertEqual(x.data[0, 0], 1.0)

        y = x.sum()
        self.assertFalse(y.is_leaf)
        self.assertIsInstance(y.item(), float)
        self.assertIn("Sum", repr(y))

        # أولوية __array_priority__ أمام مصفوفات NumPy
        t_mul = np.array([2.0, 3.0]) * Tensor([1.0, 4.0], requires_grad=True)
        self.assertIsInstance(t_mul, Tensor)
        self.assertTrue(np.array_equal(t_mul.data, np.array([2.0, 12.0])))

        t_mat = np.array([[1.0, 2.0]]) @ Tensor([[3.0], [4.0]], requires_grad=True)
        self.assertIsInstance(t_mat, Tensor)
        self.assertTrue(np.array_equal(t_mat.data, np.array([[11.0]])))

    def test_weakref_retain_graph_and_zero_grad(self):
        x = Tensor(2.0, requires_grad=True)
        y = x + x
        weak_y = y.creator.outputs[0]
        self.assertIs(weak_y(), y)
        del y
        self.assertIsNone(weak_y())

        x2 = Tensor(3.0, requires_grad=True)
        m = x2 * x2
        z = m + x2
        z.backward()
        self.assertEqual(x2.grad, 7.0)
        self.assertIsNone(m.grad)
        self.assertIsNone(z.grad)
        self.assertIsNone(m.creator)
        self.assertIsNone(z.creator)

        x3 = Tensor(3.0, requires_grad=True)
        z3 = x3 * x3 + x3
        z3.backward(retain_graph=True)
        self.assertEqual(x3.grad, 7.0)
        self.assertIsNotNone(z3.creator)
        z3.backward(retain_graph=True)
        self.assertEqual(x3.grad, 14.0)
        x3.zero_grad()
        self.assertIsNone(x3.grad)
        z3.backward()
        self.assertEqual(x3.grad, 7.0)
        self.assertIsNone(z3.creator)

    def test_arithmetic_and_broadcasting_grad_check(self):
        a = Tensor(self.rng.normal(size=(2, 3)), requires_grad=True)
        b = Tensor(self.rng.normal(size=(2, 3)), requires_grad=True)
        pos_a = Tensor(self.rng.uniform(0.5, 3.0, size=(2, 3)), requires_grad=True)
        pos_b = Tensor(self.rng.uniform(0.5, 3.0, size=(2, 3)), requires_grad=True)

        self.assertTrue(grad_check(lambda x, y: x + y, (a, b)))
        self.assertTrue(grad_check(lambda x, y: x - y, (a, b)))
        self.assertTrue(grad_check(lambda x: -x, a))
        self.assertTrue(grad_check(lambda x, y: x * y, (a, b)))
        self.assertTrue(grad_check(lambda x, y: x / y, (a, pos_b)))
        self.assertTrue(grad_check(lambda x: x ** 3, a))
        self.assertTrue(grad_check(lambda x: x ** 0.5, pos_a))
        self.assertTrue(grad_check(lambda x: x ** 0, Tensor([0.0, 2.0, -3.0], requires_grad=True)))

        self.assertTrue(grad_check(ops.exp, a))
        self.assertTrue(grad_check(ops.log, pos_a))
        self.assertTrue(grad_check(ops.sin, a))
        self.assertTrue(grad_check(ops.cos, a))
        self.assertTrue(grad_check(ops.sqrt, pos_a))

        # المعاملات العكسية
        self.assertTrue(grad_check(lambda x: (1.0 - x) + (2.0 + x) + (3.0 * x) + (6.0 / x), pos_a))

        # البثّ (Broadcasting)
        b_row = Tensor(self.rng.normal(size=(3,)), requires_grad=True)
        t3 = Tensor(self.rng.normal(size=(2, 3, 4)), requires_grad=True)
        b3 = Tensor(self.rng.normal(size=(1, 4)), requires_grad=True)
        s = Tensor(2.5, requires_grad=True)
        p_col = Tensor(self.rng.normal(size=(2, 1)), requires_grad=True)
        p_row = Tensor(self.rng.uniform(0.5, 3.0, size=(1, 3)), requires_grad=True)

        self.assertTrue(grad_check(lambda x, y: x + y, (a, b_row)))
        self.assertTrue(grad_check(lambda x, y: x * y, (t3, b3)))
        self.assertTrue(grad_check(lambda x, y: x - y, (a, s)))
        self.assertTrue(grad_check(lambda x, y: x / y, (p_col, p_row)))

    def test_shape_ops_grad_check(self):
        x = Tensor(self.rng.normal(size=(2, 3)), requires_grad=True)
        self.assertTrue(grad_check(lambda t: t.reshape(3, 2), x))
        self.assertTrue(grad_check(lambda t: ops.reshape(t, (-1,)), x))
        self.assertTrue(grad_check(lambda t: t.T, x))

        a3 = Tensor(self.rng.normal(size=(2, 3, 4)), requires_grad=True)
        self.assertTrue(grad_check(lambda t: t.transpose(2, 0, 1), a3))
        self.assertTrue(grad_check(lambda t: t.transpose(0, -1, 1), a3))
        self.assertTrue(grad_check(lambda t: ops.swapaxes(t, -2, -1), a3))
        self.assertTrue(grad_check(lambda t: ops.broadcast_to(t, (2, 3, 4)), Tensor(self.rng.normal(size=(1, 4)), requires_grad=True)))
        self.assertTrue(grad_check(lambda t: ops.sum_to_op(t, (1, 4)), a3))

    def test_matrix_reduce_ops_grad_check(self):
        a = Tensor(self.rng.normal(size=(2, 3)), requires_grad=True)
        b = Tensor(self.rng.normal(size=(3, 4)), requires_grad=True)
        self.assertTrue(grad_check(lambda x, y: x @ y, (a, b)))

        a3 = Tensor(self.rng.normal(size=(2, 3, 4)), requires_grad=True)
        b3 = Tensor(self.rng.normal(size=(2, 4, 5)), requires_grad=True)
        b2 = Tensor(self.rng.normal(size=(4, 5)), requires_grad=True)
        self.assertTrue(grad_check(lambda x, y: x @ y, (a3, b3)))
        self.assertTrue(grad_check(lambda x, y: x @ y, (a3, b2)))

        v3 = Tensor(self.rng.normal(size=(3,)), requires_grad=True)
        v3b = Tensor(self.rng.normal(size=(3,)), requires_grad=True)
        v4 = Tensor(self.rng.normal(size=(4,)), requires_grad=True)
        self.assertTrue(grad_check(lambda x, y: x @ y, (v3, v3b)))
        self.assertTrue(grad_check(lambda x, y: x @ y, (v3, b)))
        self.assertTrue(grad_check(lambda x, y: x @ y, (a, v3)))
        self.assertTrue(grad_check(lambda x, y: x @ y, (v3, a3)))
        self.assertTrue(grad_check(lambda x, y: x @ y, (a3, v4)))

        self.assertTrue(grad_check(lambda t: t.sum(), a3))
        self.assertTrue(grad_check(lambda t: t.sum(axis=(2, 0), keepdims=False), a3))
        self.assertTrue(grad_check(lambda t: t.sum(axis=-1, keepdims=True), a3))
        self.assertTrue(grad_check(lambda t: t.sum(axis=()), a3))
        self.assertTrue(grad_check(lambda t: t.mean(), a3))
        self.assertTrue(grad_check(lambda t: t.mean(axis=1, keepdims=True), a3))

    def test_shared_and_diamond_graph(self):
        x = Tensor(self.rng.normal(size=(2, 3)), requires_grad=True)
        w = Tensor(self.rng.normal(size=(3, 4)), requires_grad=True)
        b = Tensor(self.rng.normal(size=(4,)), requires_grad=True)

        # عقدة مشتركة x تُمرَّر مرتين في نفس الحساب (a * c)
        def diamond(t):
            p = t * 2.0
            q = t * 3.0
            return p * (p + q)

        self.assertTrue(grad_check(diamond, x))
        self.assertTrue(grad_check(lambda t1, t2: t1 * t2 + t1, (x, x)))
        self.assertTrue(grad_check(lambda t, wt, bt: ((t @ wt) + bt).mean(), (x, w, b)))

    def test_multi_output_pending(self):
        x = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
        p1, p2 = _Split2(2)(x)
        loss = (p1 * 2.0).sum() + (p2 * 3.0).sum()
        loss.backward()
        self.assertTrue(np.array_equal(x.grad, np.array([2.0, 2.0, 3.0, 3.0])))

        # اختبار تجاهل أحد المخرجات
        x.zero_grad()
        p1, _ = _Split2(2)(x)
        (p1 * 2.0).sum().backward()
        self.assertTrue(np.array_equal(x.grad, np.array([2.0, 2.0, 0.0, 0.0])))

        # اختبار موت المخرج الثاني فعلياً (جمع القمامة + weakref)
        x.zero_grad()
        p1 = _Split2(2)(x)[0]
        gc.collect()
        (p1 * 2.0).sum().backward()
        self.assertTrue(np.array_equal(x.grad, np.array([2.0, 2.0, 0.0, 0.0])))

    def test_deep_graph_no_recursion_error(self):
        x = Tensor(1.0, requires_grad=True)
        y = x
        factor = 1.0001
        steps = 1500
        for _ in range(steps):
            y = y * factor
        y.backward()
        self.assertTrue(np.isclose(x.grad, factor ** steps, rtol=1e-6))

    def test_higher_order_derivatives_create_graph(self):
        # y = x^3 => y' = 3x^2 = 12, y'' = 6x = 12, y''' = 6
        x = Tensor(2.0, requires_grad=True)
        (x ** 3).backward(create_graph=True)
        gx1 = x.grad
        self.assertIsInstance(gx1, Tensor)
        self.assertTrue(np.isclose(gx1.item(), 12.0))
        x.zero_grad()
        gx1.backward(create_graph=True)
        gx2 = x.grad
        self.assertIsInstance(gx2, Tensor)
        self.assertTrue(np.isclose(gx2.item(), 12.0))
        x.zero_grad()
        gx2.backward()
        self.assertTrue(np.isclose(x.grad, 6.0))

        # sin, exp + 1/x, log, sqrt
        x = Tensor(np.pi / 6, requires_grad=True)
        ops.sin(x).backward(create_graph=True)
        gx = x.grad
        x.zero_grad()
        gx.backward()
        self.assertTrue(np.isclose(x.grad, -0.5))

        x = Tensor(2.0, requires_grad=True)
        (ops.exp(x) + 1.0 / x).backward(create_graph=True)
        gx = x.grad
        x.zero_grad()
        gx.backward()
        self.assertTrue(np.isclose(x.grad, np.exp(2.0) + 0.25))

        x = Tensor(2.0, requires_grad=True)
        ops.log(x).backward(create_graph=True)
        gx = x.grad
        x.zero_grad()
        gx.backward()
        self.assertTrue(np.isclose(x.grad, -0.25))

        x = Tensor(4.0, requires_grad=True)
        ops.sqrt(x).backward(create_graph=True)
        gx = x.grad
        x.zero_grad()
        gx.backward()
        self.assertTrue(np.isclose(x.grad, -1.0 / 32.0))

        # مشتقة ثانية عبر MatMul + Broadcasting (SumTo / BroadcastTo) + Mean
        a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        b = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
        c = Tensor([0.5, -0.5], requires_grad=True)
        y = (((a @ b) + c) ** 2).mean()
        y.backward(create_graph=True)
        ga = a.grad
        self.assertIsInstance(ga, Tensor)
        a.zero_grad()
        c.zero_grad()
        ga.sum().backward()
        expected_a = 0.5 * (np.ones_like(a.data) @ b.data @ b.data.T)
        expected_c = 0.5 * (np.ones_like(a.data) @ b.data).sum(axis=0)
        self.assertTrue(np.allclose(a.grad, expected_a))
        self.assertTrue(np.allclose(c.grad, expected_c))

    def test_error_handling(self):
        with self.assertRaises(RuntimeError):
            Tensor(2.0, requires_grad=False).backward()

        with self.assertRaises(ValueError):
            Tensor([1.0, 2.0], requires_grad=True).backward()

        with self.assertRaises(ValueError):
            Tensor([1.0, 2.0], requires_grad=True).backward(np.ones(3))

        with self.assertRaises(TypeError):
            _ = Tensor(2.0, requires_grad=True) ** Tensor(3.0)

        with self.assertRaises(ValueError):
            ops.swapaxes(Tensor(np.zeros((2, 3))), 0, 5)

        with self.assertRaises(NotImplementedError):
            Function().forward(1)

        class _BadCount(Function):
            def forward(self, x, y):
                return x + y

            def backward(self, gy):
                return (gy,)

        class _BadShape(Function):
            def forward(self, x):
                return x

            def backward(self, gy):
                return Tensor(np.zeros((5,)))

        x = Tensor(1.0, requires_grad=True)
        with self.assertRaises(RuntimeError):
            _BadCount()(x, x).backward()

        with self.assertRaises(ValueError):
            _BadShape()(x).backward()

    def test_top_level_package_exports(self):
        self.assertTrue(hasattr(aldoos_mininn, "__version__"))
        self.assertIs(aldoos_mininn.Tensor, Tensor)
        self.assertIs(aldoos_mininn.Function, Function)
        self.assertIs(aldoos_mininn.Config, Config)
        self.assertIs(aldoos_mininn.no_grad, no_grad)
        self.assertIs(aldoos_mininn.ops, ops)

    def test_function_single_use_guard(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        add_op = ops.Add()
        _ = add_op(x, x)
        with self.assertRaises(RuntimeError):
            add_op(x, x)

        reshape_op = ops.Reshape((2,))
        _ = reshape_op(x)
        with self.assertRaises(RuntimeError):
            reshape_op(x)

    def test_scalar_grad_accumulation_pos_and_len(self):
        x = Tensor(3.0, requires_grad=True)
        y = x * x
        y.backward(retain_graph=True)
        self.assertIsInstance(x.grad, np.ndarray)
        self.assertEqual(x.grad.shape, ())
        self.assertEqual(float(x.grad), 6.0)

        y.backward(retain_graph=True)
        self.assertIsInstance(x.grad, np.ndarray)
        self.assertEqual(x.grad.shape, ())
        self.assertEqual(float(x.grad), 12.0)

        x.grad[()] += 1.0
        self.assertEqual(float(x.grad), 13.0)

        with self.assertRaises(TypeError):
            _ = len(x)

        v = Tensor(self.rng.normal(size=(2, 3)), requires_grad=True)
        self.assertEqual(len(v), 2)
        pv = +v
        self.assertTrue(np.array_equal(pv.data, v.data))
        self.assertIsNot(pv.data, v.data)
        self.assertTrue(grad_check(lambda t: +t, v))

    def test_getitem_grad_check_and_higher_order(self):
        a3 = Tensor(self.rng.normal(size=(2, 3, 4)), requires_grad=True)
        self.assertTrue(grad_check(lambda t: t[0], a3))
        self.assertTrue(grad_check(lambda t: t[-1], a3))
        self.assertTrue(grad_check(lambda t: t[:, 1:3], a3))
        self.assertTrue(grad_check(lambda t: t[..., -1], a3))
        self.assertTrue(grad_check(lambda t: t[:, None, :, 0], a3))
        self.assertTrue(grad_check(lambda t: t[:, [2, 0, 2], :], a3))
        self.assertTrue(grad_check(lambda t: t[[0, 1, 0], [1, 2, 1]], a3))

        mask = a3.data > 0.0
        self.assertTrue(grad_check(lambda t: t[mask], a3))

        int_idx = Tensor([2, 0, 2], dtype=np.int64)
        self.assertTrue(grad_check(lambda t: t[:, int_idx, :], a3))
        self.assertTrue(grad_check(lambda t: t[Tensor([1, 0, 1], dtype=np.int64)], a3))
        self.assertTrue(grad_check(lambda t: t[0:0], a3))

        # مشتقة عليا عبر __getitem__ و GetItemGrad
        x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        (x[1] ** 3).backward(create_graph=True)
        gx = x.grad
        self.assertIsInstance(gx, Tensor)
        self.assertTrue(np.allclose(gx.data, np.array([0.0, 12.0, 0.0])))
        x.zero_grad()
        gx.sum().backward()
        self.assertTrue(np.allclose(x.grad, np.array([0.0, 12.0, 0.0])))

        with self.assertRaises(IndexError):
            _ = x[Tensor([0.0, 1.0], dtype=np.float64)]

    def test_concat_stack_squeeze_unsqueeze(self):
        a = Tensor(self.rng.normal(size=(2, 3)), requires_grad=True)
        b = Tensor(self.rng.normal(size=(4, 3)), requires_grad=True)
        c = Tensor(self.rng.normal(size=(2, 1)), requires_grad=True)
        d = Tensor(self.rng.normal(size=(2, 4)), requires_grad=True)

        self.assertTrue(grad_check(lambda x, y: ops.concat([x, y], axis=0), (a, b)))
        self.assertTrue(grad_check(lambda x, y: ops.concat([x, y], axis=-1), (c, d)))
        self.assertTrue(grad_check(lambda x: ops.concat([x], axis=0), a))

        s1 = Tensor(self.rng.normal(size=(2, 3)), requires_grad=True)
        s2 = Tensor(self.rng.normal(size=(2, 3)), requires_grad=True)
        self.assertTrue(grad_check(lambda x, y: ops.stack([x, y], axis=0), (s1, s2)))
        self.assertTrue(grad_check(lambda x, y: ops.stack([x, y], axis=1), (s1, s2)))
        self.assertTrue(grad_check(lambda x, y: ops.stack([x, y], axis=-1), (s1, s2)))

        sc1 = Tensor(2.0, requires_grad=True)
        sc2 = Tensor(-3.0, requires_grad=True)
        self.assertTrue(grad_check(lambda x, y: ops.stack([x, y], axis=0), (sc1, sc2)))

        sq_in = Tensor(self.rng.normal(size=(1, 3, 1, 2)), requires_grad=True)
        self.assertTrue(grad_check(lambda t: t.squeeze(), sq_in))
        self.assertTrue(grad_check(lambda t: t.squeeze(axis=0), sq_in))
        self.assertTrue(grad_check(lambda t: t.squeeze(axis=-2), sq_in))
        self.assertTrue(grad_check(lambda t: t.unsqueeze(0), s1))
        self.assertTrue(grad_check(lambda t: t.unsqueeze(-1), s1))
        self.assertTrue(grad_check(lambda t: ops.unsqueeze(t, 1), s1))

        # مشتقات عليا عبر concat و stack
        x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        y_cat = (ops.concat([x[:2], x[1:]]) ** 3).sum()
        y_cat.backward(create_graph=True)
        gx_cat = x.grad
        self.assertTrue(np.allclose(gx_cat.data, np.array([3.0, 24.0, 27.0])))
        x.zero_grad()
        gx_cat.sum().backward()
        self.assertTrue(np.allclose(x.grad, np.array([6.0, 24.0, 18.0])))

        x.zero_grad()
        y_st = (ops.stack([x, x * 2.0], axis=0) ** 2).sum()
        y_st.backward(create_graph=True)
        gx_st = x.grad
        self.assertTrue(np.allclose(gx_st.data, np.array([10.0, 20.0, 30.0])))
        x.zero_grad()
        gx_st.sum().backward()
        self.assertTrue(np.allclose(x.grad, np.array([10.0, 10.0, 10.0])))

        with self.assertRaises(ValueError):
            ops.concat([])
        with self.assertRaises(ValueError):
            ops.stack([])
        with self.assertRaises(ValueError):
            ops.stack([a, b], axis=0)
        with self.assertRaises(ValueError):
            ops.stack([s1, s2], axis=3)
        with self.assertRaises(ValueError):
            s1.unsqueeze(3)
        with self.assertRaises(ValueError):
            s1.squeeze(axis=0)

    def test_dtype_preservation_and_mixed_requires_grad_concat_stack(self):
        # الحفاظ على dtype في GetItem و GetItemGrad مع float64 و float32
        for dtype in (np.float64, np.float32):
            x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True, dtype=dtype)
            y = x[:, 1]
            self.assertEqual(y.dtype, dtype)
            y.sum().backward()
            self.assertEqual(x.grad.dtype, dtype)
            self.assertTrue(np.array_equal(x.grad, np.array([[0.0, 1.0], [0.0, 1.0]], dtype=dtype)))

            x.zero_grad()
            y2 = (x[:, 1] ** 2).sum()
            y2.backward(create_graph=True)
            gx = x.grad
            self.assertIsInstance(gx, Tensor)
            self.assertEqual(gx.dtype, dtype)
            x.zero_grad()
            gx.sum().backward()
            self.assertEqual(x.grad.dtype, dtype)
            self.assertTrue(np.array_equal(x.grad, np.array([[0.0, 2.0], [0.0, 2.0]], dtype=dtype)))

        # مدخلات مختلطة requires_grad=True / False / np.ndarray في concat و stack
        a_grad = Tensor([[1.0, 2.0]], requires_grad=True)
        b_nograd = Tensor([[3.0, 4.0]], requires_grad=False)
        raw_np = np.array([[5.0, 6.0]], dtype=np.float64)

        yc = ops.concat([a_grad, b_nograd, raw_np], axis=0)
        self.assertTrue(yc.requires_grad)
        weights = Tensor([[2.0, 3.0], [5.0, 7.0], [11.0, 13.0]])
        (yc * weights).sum().backward()
        self.assertEqual(a_grad.grad.dtype, a_grad.dtype)
        self.assertTrue(np.array_equal(a_grad.grad, np.array([[2.0, 3.0]])))
        self.assertIsNone(b_nograd.grad)

        a_grad.zero_grad()
        ys = ops.stack([a_grad, b_nograd, raw_np], axis=1)
        self.assertEqual(ys.shape, (1, 3, 2))
        self.assertTrue(ys.requires_grad)
        (ys * 4.0).sum().backward()
        self.assertEqual(a_grad.grad.dtype, a_grad.dtype)
        self.assertTrue(np.array_equal(a_grad.grad, np.array([[4.0, 4.0]])))
        self.assertIsNone(b_nograd.grad)

        # عندما لا يتطلّب أي مدخل تدرّجاً يبقى الخرج خارج المخطط
        yc_ng = ops.concat([b_nograd, raw_np], axis=0)
        ys_ng = ops.stack([b_nograd, raw_np], axis=0)
        self.assertFalse(yc_ng.requires_grad)
        self.assertIsNone(yc_ng.creator)
        self.assertFalse(ys_ng.requires_grad)
        self.assertIsNone(ys_ng.creator)


if __name__ == "__main__":
    unittest.main()
