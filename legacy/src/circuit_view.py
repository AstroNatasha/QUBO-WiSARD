"""Display helper: draw a k-local cost term as a CNOT ladder plus an Rz rotation.

This module contains no formulation and no solver logic. It exists only so that the
presentation notebook can show the circuit without carrying forty lines of drawing
code in a slide cell.

The circuit drawn is the standard exact implementation of

    exp(-i * gamma * c * Z_{q1} Z_{q2} ... Z_{qk})

namely a CNOT ladder that accumulates the parity of the k qubits onto the last one, a
single Rz(2*gamma*c) on that qubit, and the inverse ladder. It uses 2(k-1) CNOTs and
one Rz, and introduces NO auxiliary qubits.

Nothing here is executed as a solver. It is illustrative of the representation only.
"""

from __future__ import annotations

import matplotlib.pyplot as plt


def qiskit_available():
    try:
        import qiskit  # noqa: F401
        return True
    except ImportError:
        return False


def build_qiskit_circuit(k, angle=None):
    """Return a qiskit QuantumCircuit for the k-local phase rotation, or None.

    Returns None when qiskit is not installed, so callers can fall back to the
    matplotlib drawing without a try/except of their own.
    """
    if not qiskit_available():
        return None
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    theta = Parameter("2*gamma*c") if angle is None else angle
    qc = QuantumCircuit(k)
    for q in range(k - 1):
        qc.cx(q, q + 1)
    qc.rz(theta, k - 1)
    for q in reversed(range(k - 1)):
        qc.cx(q, q + 1)
    return qc


def draw_phase_rotation(k=4, qubit_labels=None, angle_label=r"$2\gamma c$", ax=None,
                        fontsize=15, prefer_qiskit=True):
    """Draw the k-local phase rotation circuit.

    Uses qiskit's own drawer when qiskit is installed, otherwise a matplotlib
    rendering of the same circuit. Returns the matplotlib Axes.
    """
    if prefer_qiskit and qiskit_available():
        # NOTE: qiskit's matplotlib drawer needs pylatexenc, an optional
        # sub-dependency. Falling back rather than raising keeps the notebook
        # runnable on any install, which matters more here than prettier output.
        try:
            qc = build_qiskit_circuit(k)
            if ax is None:
                _, ax = plt.subplots(figsize=(11, 0.9 * k + 1.2))
            qc.draw(output="mpl", ax=ax, style={"fontsize": fontsize})
            ax.set_title(
                f"k-local phase rotation, k = {k} (qiskit)\n"
                f"{2 * (k - 1)} CNOTs + 1 Rz, no ancillas",
                fontsize=fontsize + 2,
            )
            return ax
        except Exception as exc:
            print(f"[circuit_view] qiskit drawer unavailable ({type(exc).__name__}); "
                  "using the matplotlib rendering of the same circuit")
            if ax is not None:
                ax.clear()

    return _draw_matplotlib(k, qubit_labels, angle_label, ax, fontsize)


def _draw_matplotlib(k, qubit_labels, angle_label, ax, fontsize):
    if qubit_labels is None:
        qubit_labels = [f"$q_{{{i + 1}}}$" for i in range(k)]

    n_cols = 2 * (k - 1) + 1
    if ax is None:
        _, ax = plt.subplots(figsize=(1.35 * n_cols + 3.0, 0.95 * k + 1.4))

    x_left, x_right = 0.0, float(n_cols + 1)
    y = {q: float(k - 1 - q) for q in range(k)}

    # wires
    for q in range(k):
        ax.plot([x_left, x_right], [y[q], y[q]], color="0.25", lw=1.6, zorder=1)
        ax.text(x_left - 0.35, y[q], qubit_labels[q], ha="right", va="center",
                fontsize=fontsize + 1)

    def cnot(col, control, target):
        x = float(col)
        ax.plot([x, x], [y[control], y[target]], color="#1f4e79", lw=2.0, zorder=2)
        ax.plot([x], [y[control]], marker="o", ms=10, color="#1f4e79", zorder=3)
        ax.plot([x], [y[target]], marker="o", ms=17, mfc="white",
                mec="#1f4e79", mew=2.0, zorder=3)
        ax.plot([x - 0.16, x + 0.16], [y[target], y[target]], color="#1f4e79",
                lw=2.0, zorder=4)
        ax.plot([x, x], [y[target] - 0.16, y[target] + 0.16], color="#1f4e79",
                lw=2.0, zorder=4)

    col = 1
    for q in range(k - 1):
        cnot(col, q, q + 1)
        col += 1

    # Rz box on the last qubit
    x = float(col)
    ax.add_patch(plt.Rectangle((x - 0.46, y[k - 1] - 0.32), 0.92, 0.64,
                               facecolor="#ffd27f", edgecolor="#8a5a00",
                               lw=2.0, zorder=5))
    ax.text(x, y[k - 1], f"$R_z$\n{angle_label}", ha="center", va="center",
            fontsize=fontsize - 2, zorder=6)
    col += 1

    for q in reversed(range(k - 1)):
        cnot(col, q, q + 1)
        col += 1

    ax.set_xlim(x_left - 1.6, x_right + 0.2)
    ax.set_ylim(-0.9, k - 1 + 0.9)
    ax.axis("off")
    ax.set_title(
        f"One k-local cost term as a phase rotation, k = {k}\n"
        r"$\exp(-i\gamma c\, Z_{q_1}Z_{q_2}\cdots Z_{q_k})$"
        f"   =   {2 * (k - 1)} CNOTs + 1 $R_z$, no ancillas",
        fontsize=fontsize + 2, pad=14,
    )
    ax.text(0.5, -0.72, "CNOT ladder\n(accumulate parity)", ha="center",
            va="top", fontsize=fontsize - 3, color="#1f4e79",
            transform=ax.transData)
    ax.text(float(k), -0.72, "phase", ha="center", va="top",
            fontsize=fontsize - 3, color="#8a5a00", transform=ax.transData)
    ax.text(float(n_cols + 0.5) - 0.5, -0.72, "inverse ladder\n(restore basis)",
            ha="center", va="top", fontsize=fontsize - 3, color="#1f4e79",
            transform=ax.transData)
    return ax
