# Newton Fractals

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Stchcm/newton-fractals/blob/main/newton_fractals.ipynb)

Visualizing the basins of attraction of Newton's method for nonlinear systems $F:\mathbb{R}^2 \to \mathbb{R}^2$.

<p align="center"><img src="images/z8.png" width="420" alt="Newton fractal of z^8 + 15z^4 - 16"></p>

Every point of a grid is used as a starting guess. Points are coloured by the root they converge to and shaded by how fast they get there. Black regions never converge.

Group project for **NUMA01 – Numerical Analysis: Computational Programming with Python**, Lund University (BSc Mathematics, year 1).

## Features

- Vectorized Newton iteration over the whole grid with NumPy (no Python loops over pixels)
- Exact Jacobian or forward-difference approximation
- Simplified Newton (Jacobian fixed at the starting point) for comparison
- Automatic detection and labelling of roots
- Interactive explorer (function, zoom, colormap) in the notebook

## Results

| $z^3 - 1$ | $z^3 - 2z - 2$ (black: attracting 2-cycle $0 \leftrightarrow 1$) |
|:---:|:---:|
| <img src="images/z3_minus_1.png" width="400"> | <img src="images/z3_2z_2.png" width="400"> |

The full walkthrough is in [`newton_fractals.ipynb`](newton_fractals.ipynb).

## Usage

```bash
pip install -r requirements.txt
jupyter notebook newton_fractals.ipynb
```

```python
from fractal2d import Fractal2D

f = Fractal2D(lambda x, y: x**3 - 3*x*y**2 - 1,   # Re(z^3 - 1)
              lambda x, y: 3*x**2*y - y**3)       # Im(z^3 - 1)
f.plotIter(iters=40, tol=1e-6, x_min=-2, x_max=2, y_min=-2, y_max=2, Nx=600, Ny=600)
```

## Structure

```
fractal2d.py            Fractal2D class and Newton solvers
newton_fractals.ipynb   Walkthrough with figures and interactive explorer
images/                 Figures used in this README
```
