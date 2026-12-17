"""
Newton fractals for maps F: R^2 -> R^2.

Every point of a grid is used as a starting guess for Newton's method.
Points are coloured by the root they converge to, and optionally shaded
by how fast they get there.
"""
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Newton steps (vectorised: x and y may be scalars or whole numpy grids)
# ---------------------------------------------------------------------------

def _solve2x2(j11, j12, j21, j22, f1, f2):
    """Solve [[j11, j12], [j21, j22]] @ [dx, dy] = [f1, f2] by Cramer's rule."""
    det = j11 * j22 - j12 * j21
    return (j22 * f1 - j12 * f2) / det, (j11 * f2 - j21 * f1) / det


def NewtonExact(f1, f2, j11, j12, j21, j22, x, y):
    """One Newton step using the analytic Jacobian."""
    dx, dy = _solve2x2(j11(x, y), j12(x, y), j21(x, y), j22(x, y), f1(x, y), f2(x, y))
    return x - dx, y - dy


def NewtonNumeric(f1, f2, x, y, h=1e-5):
    """One Newton step using a forward-difference approximation of the Jacobian."""
    f1xy, f2xy = f1(x, y), f2(x, y)
    j11 = (f1(x + h, y) - f1xy) / h
    j12 = (f1(x, y + h) - f1xy) / h
    j21 = (f2(x + h, y) - f2xy) / h
    j22 = (f2(x, y + h) - f2xy) / h
    dx, dy = _solve2x2(j11, j12, j21, j22, f1xy, f2xy)
    return x - dx, y - dy


def first_zero(a):
    """Index of the first zero entry of an array, or None."""
    idx = np.argwhere(a == 0)
    return tuple(idx[0]) if len(idx) else None


# ---------------------------------------------------------------------------
# Fractal class
# ---------------------------------------------------------------------------

class Fractal2D:
    def __init__(self, f1, f2, Jacobian=None):
        """
        f1, f2   : the two components of F(x, y).
        Jacobian : optional list [df1/dx, df1/dy, df2/dx, df2/dy].
                   If omitted, the Jacobian is approximated numerically.
        """
        self.f1, self.f2 = f1, f2
        self.exactJacobian = Jacobian is not None
        self.J = Jacobian

    def Newton(self, x, y, h=1e-5):
        if self.exactJacobian:
            return NewtonExact(self.f1, self.f2, *self.J, x, y)
        return NewtonNumeric(self.f1, self.f2, x, y, h)

    def NewtonSimp(self, x, y, iters, h=1e-5):
        """Simplified Newton: the Jacobian is evaluated once, at the starting point."""
        if self.exactJacobian:
            j11, j12, j21, j22 = (J(x, y) for J in self.J)
        else:
            f1xy, f2xy = self.f1(x, y), self.f2(x, y)
            j11 = (self.f1(x + h, y) - f1xy) / h
            j12 = (self.f1(x, y + h) - f1xy) / h
            j21 = (self.f2(x + h, y) - f2xy) / h
            j22 = (self.f2(x, y + h) - f2xy) / h
        for _ in range(iters):
            dx, dy = _solve2x2(j11, j12, j21, j22, self.f1(x, y), self.f2(x, y))
            x, y = x - dx, y - dy
        return x, y

    def MakeGrid(self, x_min, x_max, y_min, y_max, Nx, Ny):
        x = np.linspace(x_min, x_max, Nx)
        y = np.linspace(y_min, y_max, Ny)
        self.X, self.Y = np.meshgrid(x, y)

    def indexRoots(self, tol=1e-6, root_tol=1e-4):
        """
        Label every grid point by the root it converged to (1, 2, ...).
        Points that did not converge get the label 0.
        """
        converged = np.isclose(self.f1(self.X, self.Y), 0, atol=tol) & \
                    np.isclose(self.f2(self.X, self.Y), 0, atol=tol)
        res = converged.astype(np.int32) - 1      # 0 = converged, unlabelled; -1 = diverged
        self.roots = []
        i = 1
        while (k := first_zero(res)) is not None:
            x0, y0 = self.X[k], self.Y[k]
            self.roots.append((x0, y0))
            same_root = np.isclose(self.X, x0, atol=root_tol) & np.isclose(self.Y, y0, atol=root_tol)
            res[same_root & (res == 0)] = i
            i += 1
        res[res == -1] = 0
        return res

    def _iterate(self, iters, tol, simplified):
        """Run Newton on the whole grid; count iterations spent at a root."""
        hits = np.zeros(self.X.shape, np.int32)
        if simplified:
            self.X, self.Y = self.NewtonSimp(self.X, self.Y, iters)
            return hits
        for _ in range(iters):
            self.X, self.Y = self.Newton(self.X, self.Y)
            hits += np.isclose(self.f1(self.X, self.Y), 0, atol=tol) & \
                    np.isclose(self.f2(self.X, self.Y), 0, atol=tol)
        return hits

    def plot(self, iters, tol, x_min, x_max, y_min, y_max, Nx, Ny,
             simplified=False, cmap="jet", ax=None):
        """Basins of attraction: colour = root the point converges to (dark = no convergence)."""
        self.MakeGrid(x_min, x_max, y_min, y_max, Nx, Ny)
        with np.errstate(all="ignore"):
            self._iterate(iters, tol, simplified)
            roots = self.indexRoots(tol)
        rgba = plt.get_cmap(cmap)(plt.Normalize(1, max(roots.max(), 2))(roots))
        rgba[roots == 0] = (0, 0, 0, 1)
        return self._show(rgba, (x_min, x_max, y_min, y_max), ax)

    def plotIter(self, iters, tol, x_min, x_max, y_min, y_max, Nx, Ny,
                 cmap="jet", ax=None):
        """Same as plot(), but shaded by convergence speed (brighter = faster)."""
        self.MakeGrid(x_min, x_max, y_min, y_max, Nx, Ny)
        with np.errstate(all="ignore"):
            hits = self._iterate(iters, tol, simplified=False)
            roots = self.indexRoots(tol)
        colour = plt.get_cmap(cmap)(plt.Normalize(1, max(roots.max(), 2))(roots))
        shade = plt.Normalize(hits.min(), max(hits.max(), 1))(hits)[..., None] ** 2
        rgba = colour.copy()
        rgba[..., :3] *= shade
        rgba[roots == 0] = (0, 0, 0, 1)
        return self._show(rgba, (x_min, x_max, y_min, y_max), ax)

    @staticmethod
    def _show(rgba, extent, ax):
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 8 * (extent[3] - extent[2]) / (extent[1] - extent[0])))
        ax.imshow(rgba, origin="lower", extent=extent, interpolation="nearest")
        ax.set_axis_off()
        return ax
