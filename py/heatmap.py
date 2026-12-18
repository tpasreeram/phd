import itertools
import numpy as np
import matplotlib.pyplot as plt
from qutip import *
import couplings as cp

def make_two_exc_basis(N):
    return list(itertools.combinations(range(N), 2))   # i < j

def build_heff(gmat, N, n_exc):
    gmat = np.asarray(gmat, dtype=complex)
    a_ops = enr_destroy([2] * N, excitations=n_exc)

    H_eff = 0 * a_ops[0].dag() * a_ops[0]
    for i in range(N):
        for j in range(N):
            if abs(gmat[i, j]) > 1e-15:
                H_eff += -0.5j * gmat[i, j] * a_ops[i].dag() * a_ops[j]
    return H_eff, a_ops

def fock_state(N, n_exc, occ):
    return enr_fock([2] * N, excitations=n_exc, state=occ)

def get_basis_indices(N, n_exc, basis_pairs):
    indices = {}

    for i, j in basis_pairs:
        occ = [0] * N
        occ[i] = 1
        occ[j] = 1

        state = fock_state(N, n_exc, occ).full().ravel()
        indices[(i, j)] = np.argmax(np.abs(state))
    return indices

def decompose_eigenstate(eigenstate, N, basis_pairs, basis_indices):
    A = np.zeros((N, N), dtype=complex)
    for i, j in basis_pairs:
        amplitude = eigenstate[basis_indices[(i,j)]]

        A[i, j] = amplitude
        A[j, i] = amplitude
    return A

def analyse_heff(gmat, N, n_exc=2, n_states=None, sort_by="decay"):
    H_eff, a_ops = build_heff(gmat, N, n_exc)

    H_dense = H_eff.full()
    evals, evecs_cols = np.linalg.eig(H_dense)

    if sort_by == "decay":
        order = np.argsort(np.imag(evals))
    else:
        order = np.argsort(np.real(evals))

    evals = evals[order]
    evecs_cols = evecs_cols[:, order]

    if n_states is not None:
        evals = evals[:n_states]
        evecs_cols = evecs_cols[:, :n_states]

    basis_pairs = make_two_exc_basis(N)
    basis_indices = get_basis_indices(N, n_exc, basis_pairs)

    M = len(evals)
    intensities = np.zeros((M, N, N))

    for k in range(M):
        vec = evecs_cols[:, k].copy()
        vec /= np.linalg.norm(vec)

        A = decompose_eigenstate(vec, N, basis_pairs, basis_indices)
        intensities[k] = np.abs(A) ** 2

    return evals, intensities, basis_pairs, evecs_cols, a_ops, H_dense


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_eigenstate_heatmaps(evals, intensities, N, selected, ncols=4, cmap="inferno", title_prefix="Eigenstate"):
    M     = len(evals)
    ncols = min(ncols, M, 4)
    nrows = (M + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(3.5 * ncols, 3.2 * nrows),
                              squeeze=False)
    fig.suptitle("Two-excitation decomposition of H_eff eigenstates",
                 fontsize=14, y=1.01)

    times = np.linspace(0, 20, 500)
    g2_all = []

    for k in range(M):
    # for k in selected:
        r, c  = divmod(k, ncols)
        # if k == 54:
        #     r = 0
        #     c = 0
        # elif k == 169:
        #     r = 0
        #     c = 1
        # elif k ==189:
        #     r = 0
        #     c = 2
        ax    = axes[r][c]

        vmax = intensities[k].max() or 1.0
        im    = ax.imshow(intensities[k], origin="lower",
                          cmap=cmap, vmin=0, vmax=vmax,
                          aspect="equal")
        E     = evals[k]
        add = ""
        if k == 54:
            add = "(superradiant 10 & 11)"
        elif k == 169:
            add = "(subradiant 9 & 10)"
        elif k == 189:
            add = "(subradiant 6 & 14)"
        label = (f"{title_prefix} {k} {add}\n"
                 f"E = {E.real:.3g}{E.imag:+.3g}i\n")
        ax.set_title(label, fontsize=8)
        ax.set_xlabel("site j", fontsize=7)
        ax.set_ylabel("site i", fontsize=7)
        ax.set_xticks(ticks=[0, 9, 19], labels=['1', '10', '20'])
        ax.set_yticks(ticks=[0, 9, 19], labels=['1', '10', '20'])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label=r"$|c_{ij}|^2$")

    # hide unused axes
    for k in range(M, nrows * ncols):
        r, c = divmod(k, ncols)
        axes[r][c].set_visible(False)
    
    plt.tight_layout()
    return fig

def build_ops(gmat, N, n_exc, tol=1e-4):
    Gamma, alpha = np.linalg.eigh(gmat)

    a_ops = enr_destroy([2]*N, excitations=n_exc)
    c_ops = []
    for nu in range(N):
        if Gamma[nu] > tol:
            O_nu = sum(alpha[i, nu] * a_ops[i] for i in range(N))
            c_ops.append(np.sqrt(2 * Gamma[nu]) * O_nu)
    return c_ops, a_ops

def calculate_g2_channels(gmat, N, n_exc, psi0, times, tol=1e-4):
    # Diagonalize decay matrix
    Gamma, alpha = np.linalg.eigh(gmat)

    # Construct annihilation operators
    a_ops = enr_destroy([2]*N, excitations=n_exc)

    # Construct collective operators O_nu
    O_ops = []

    for nu in range(N):
        if Gamma[nu] > tol:
            O_nu = sum(alpha[i, nu] * a_ops[i]
                       for i in range(N))
            O_ops.append((Gamma[nu], O_nu))

    # Construct collapse operators
    c_ops = [
        np.sqrt(2*gamma) * O
        for gamma, O in O_ops
    ]

    # Intensity operator
    I_op = 0 * a_ops[0]

    for gamma, O in O_ops:
        I_op += gamma * O.dag() * O

    # Second-order correlation operator
    G2_op = 0 * I_op

    for gamma_nu, O_nu in O_ops:
        for gamma_mu, O_mu in O_ops:

            G2_op += (
                gamma_nu * gamma_mu
                * O_nu.dag()
                * O_mu.dag()
                * O_mu
                * O_nu
            )

    # Initial density matrix
    rho0 = ket2dm(psi0)

    # Solve master equation
    result = mesolve(
        0 * I_op,
        rho0,
        times,
        c_ops,
        e_ops=[I_op, G2_op]
    )

    intensity = np.real(result.expect[0])
    numerator = np.real(result.expect[1])

    # Calculate normalized g2
    g2 = np.full(len(times), np.nan)

    mask = intensity > 1e-14
    g2[mask] = numerator[mask] / intensity[mask]**2

    return g2, intensity, numerator


if __name__ == "__main__":
    # ── define your system here ──────────────────────────────────────────────
    N     = 20         # number of sites
    n_exc = 2          # two-excitation sector
    selected = [54, 169, 189]
    # ─────────────────────────────────────────────────────────────────────────

    times = np.linspace(0, 20, 500)

    occ = [0] * N
    occ[9] = 1
    occ[10] = 1
        
    occupatoins = [9, 10]

    psi0 = fock_state(N, n_exc, occ)
    
    gmat = cp.ssh(N, 0, 1, .25, .75)
    g2, intensity, numerator = calculate_g2_channels(
        gmat, N, n_exc, psi0, times
    )

    plt.figure(figsize=(7, 4))
    plt.plot(times, g2, linewidth=2)

    plt.xlabel(r"$t$")
    plt.ylabel(r"$g^{(2)}(t)$")
    plt.title(f"Excitation sites: {occupatoins[0]}, {occupatoins[1]}")

    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # for i in [.250]:
    #     gmat = cp.ssh(N, 0, 1, i, 1 - i)
    #     taus = np.linspace(0, 20, 500)
    #     phi = 0.0
    #     u = np.exp(1j * phi * np.arange(N))
    #
    #     print("Building H_eff and diagonalising …")
    #     evals, intensities, basis_pairs, evecs, a_ops, H = analyse_heff(
    #         gmat, N, n_exc=n_exc, sort_by="decay"
    #     )
    #
    #     weights = intensities.reshape(len(intensities), -1).sum(axis=1)
    #     keep    = weights > 1e-12
    #     evals2 = np.asarray(evals)[keep]
    #     intensities2 = np.asarray(intensities)[keep]
    #
    #     # print(f"Found {len(evals)} eigenstates")
    #     # for k, E in enumerate(evals):
    #     #     print(f"  [{k:2d}]  E = {E.real:+.6f} {E.imag:+.6f}i  "
    #     #         f"  decay rate = {-2*E.imag:.6f}")
    #
    #     fig1 = plot_eigenstate_heatmaps(evals2, intensities2, N, selected, ncols=4)
    #     fig1.savefig(f"heff_eigenstates_{i:.2f}.png", dpi=150, bbox_inches="tight")
    #     print(f"Saved: heff_eigenstates_{i:.2f}.png")
    #     plt.show()
