class Tensor:
    def __init__(self, data):
        self.data = float(data)
        self.grad = None
        self.creator = None

    # --- ربط الرموز الحسابية مباشرة (Operator Overloading) ---
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return Add().forward(self, other)

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return Mul().forward(self, other)

    def backward(self):
        if self.grad is None:
            self.grad = 1.0
        if self.creator is None:
            return
        self.creator.backward(self.grad)


# دالة مساعدة لمراكمة التدرجات (تمنع مسح المشتق السابق)
def accumulate_grad(tensor, grad):
    if tensor.grad is None:
        tensor.grad = grad
    else:
        tensor.grad = tensor.grad + grad


class Mul:
    def forward(self, x, y):
        self.x, self.y = x, y
        out = Tensor(x.data * y.data)
        out.creator = self
        return out

    def backward(self, grad_from_above):
        accumulate_grad(self.x, self.y.data * grad_from_above)
        accumulate_grad(self.y, self.x.data * grad_from_above)
        self.x.backward()
        self.y.backward()


class Add:
    def forward(self, x, y):
        self.x, self.y = x, y
        out = Tensor(x.data + y.data)
        out.creator = self
        return out

    def backward(self, grad_from_above):
        accumulate_grad(self.x, 1.0 * grad_from_above)
        accumulate_grad(self.y, 1.0 * grad_from_above)
        self.x.backward()
        self.y.backward()


# --- تجربة 1: نفس المعادلة القديمة بس بطريقة PyTorch النظيفة! ---
x = Tensor(2.0)
y = Tensor(3.0)
w = Tensor(5.0)

z = (x * y) + w
z.backward()
print(f"z = {z.data} | x.grad = {x.grad} (متوقع: 3.0) | y.grad = {y.grad} (متوقع: 2.0)")

# --- تجربة 2: استخدام نفس المتغير مرتين (x + x) ---
x2 = Tensor(4.0)
z2 = x2 + x2
z2.backward()
print(f"z2 = {z2.data} | x2.grad = {x2.grad} (متوقع: 2.0)")