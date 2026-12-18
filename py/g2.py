import qutip
import numpy as np
import couplings as cp

def build_ops(gmat, N, n_exc=2, tol=1e-6):
    Gamma, alpha = np.linalg.eigh(gmat)
    a_ops = enr_destroy([2]*n, excitations=n_exc)
    c_ops = []

    for nu in range(N):
        if Gamma[nu] > tol:
            O_nu = sum(alpha[i, nu], * a_ops[i] for i in range(N))
            c_ops.append(np.sqrt(Gamma[nu]) * O_nu)
    return c_ops, a_ops

def eigenstate_ket(vec, N, n_exc=2):
    ref = enr_fock(N, n_exc, [1, 1] + [0] * (N - 2))
    return Qobj(vec / np.linalg.norm(vec), dims=ref.dims)

def g2(gmat, N, n_exc=2, picks, taus):
    c_ops, a_ops = build_ops(gmat, N, n_exc)
    c = sum(u[j] * a_ops[j] for j in range(N))
    
    out = {}
    for k in picks:
        psi = eigenstate_ket(evecs[:, k], N, n_exc)
        g2, G2 = coherence_function_g2(H0, psi, taus, c_ops, c)
        out[k] = np.real(g2)
    return out

def main():
    taus = np.linspace(0, 20, 200)
    picks = [54, 169, 189]
    u = np.exp(1j * 0.0 * np.arange(N))
    gmat = cp.ssh(N, 0, 1, 0.75, 0.25)



import numpy as np
import qutip as qt
from qutip import enr_destroy, enr_fock, Qobj
from qutip import coherence_function_g2

import couplings as cp




def main():

    N = 6  # Change to your system size

    taus = np.linspace(0, 20, 200)

    picks = [54, 169, 189]

    u = np.ones(N, dtype=complex)

    gmat = cp.ssh(N, 0, 1, 0.75, 0.25)

    # You must define/load your Hamiltonian and eigenvectors here:
    # H0 = ...
    # evals, evecs = H0.eigenstates()

    results = calculate_g2(
        H0,
        evecs,
        gmat,
        N,
        picks,
        taus,
        u=u
    )

    return taus, results


if __name__ == "__main__":
    taus, results = main()
