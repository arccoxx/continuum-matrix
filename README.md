# continuum-matrix
A matrix with no discrete dimensionality or indexing — a pure continuum object that is itself a matrix. First public description by Aidan Collins.

---

# Continuum Matrix

**Inventor / author: Aidan Collins**

The "continuum matrix" framing, and its description here, are Aidan Collins's.

Aidan Collins is the first to publicly describe this object as a "continuum matrix". This claim is about the naming and framing only. The underlying mathematics is prior work: [Schwartz kernel theorem](https://en.wikipedia.org/wiki/Schwartz_kernel_theorem), [Green's function](https://en.wikipedia.org/wiki/Green%27s_function), [Integral transform](https://en.wikipedia.org/wiki/Integral_transform), [Hilbert–Schmidt operator](https://en.wikipedia.org/wiki/Hilbert%E2%80%93Schmidt_operator).

## The concept

A matrix with no discrete dimensionality and no discrete indexing.

A continuous object, a continuum object, that is in and of itself a matrix.

It is perfectly rendered and perfectly pure:
it is just, in itself, itself a matrix,
and therefore it can be rendered.

## Discrete vs continuum

| | Discrete matrix | Continuum matrix |
|---|---|---|
| Indices | $i, j$ in finite sets | $x, y$ in a continuum |
| Shape | finite $n \times m$ | no finite shape |
| Structure | container of entries $A_{ij}$ | the object *is* its own structure: a function $K(x,y)$ |
| Product | sum | integral |

## Math

Discrete matrix acts on a vector:

$$
(Av)_i = \sum_j A_{ij}\, v_j
$$

Continuum matrix (integral operator) acts on a function:

$$
(Kf)(x) = \int K(x,y)\, f(y)\, dy
$$

Product of continuum matrices:

$$
(KL)(x,z) = \int K(x,y)\, L(y,z)\, dy
$$

Identity becomes the Dirac delta:

$$
\delta(x-y)
$$

## Literature connections

- **Integral kernel / integral operator** (Fredholm): the standard technical name. A function $K(x,y)$ with continuous indices, where matrix multiplication becomes integration.
- **Green's functions**: the kernel that inverts a differential operator, $L\,G(x,y) = \delta(x-y)$.
- **Schwartz kernel theorem**: every continuous linear map from test functions to distributions has a distributional kernel $K(x,y)$, so kernels are the general continuum matrices.
- **Hilbert–Schmidt operators**: kernels with $\iint |K(x,y)|^2\,dx\,dy < \infty$, the continuum analog of a finite Frobenius norm. They are compact, and their singular value expansion is the continuum SVD.

## Open question

Aidan raised: **why must the word "therefore" be stated twice in the formulation, and what does that repetition mean?**

Unresolved hypotheses (not conclusions):

1. One "therefore" for being a matrix, and one "therefore" for being renderable.
2. A self-reference / fixed point: the object referring back to itself.
3. A deliberate double emphasis in the spoken formulation.

## Prototype in PyTorch

$K(x,y)$ as a callable, and as a discretized grid tensor.
The integral operator is computed with `torch.trapezoid` over a sampled grid, and equivalently with `torch.matmul` using quadrature weights.

```python
import torch
def heat(t, x, y):                       # heat kernel K_t(x, y)
    return torch.exp(-(x - y)**2 / (4*t)) / (4*torch.pi*t)**0.5
n, L = 801, 10.0
x = torch.linspace(-L, L, n, dtype=torch.float64)
w = torch.full((n,), 2*L/(n-1), dtype=torch.float64); w[0] *= 0.5; w[-1] *= 0.5
X, Y = x[:, None], x[None, :]
f = torch.exp(-X[:, 0]**2)               # input function: Gaussian
Ks = heat(0.2, X, Y)                     # discretized grid tensor (n x n)
out_trap = torch.trapezoid(Ks * f[None, :], x, dim=1)
out_mm   = torch.matmul(Ks * w[None, :], f)
s, t = 0.2, 0.3
comp = torch.matmul(heat(s, X, Y) * w[None, :], heat(t, X, Y))
m = n // 4                               # interior, away from truncated edges
err_comp = (comp - heat(s+t, X, Y))[m:-m, m:-m].abs().max()
```

Run on the box (PyTorch 2.15.0+cpu, float64):

| Check | Max abs. difference |
|---|---|
| `trapezoid` vs `matmul` | $7.8 \times 10^{-16}$ |
| operator vs closed form $e^{-x^2/(1+4s)}/\sqrt{1+4s}$ | $8.9 \times 10^{-16}$ |
| composition $K_s K_t$ vs $K_{s+t}$ (interior) | $8.9 \times 10^{-16}$ |

In production, the sampled grid could be swapped for a learned kernel network (e.g. neural operators).

---

*Dec 8, 2026*
