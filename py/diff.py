import time

import numpy as np
import scipy
import matplotlib.pyplot as plt
from qutip import *

import couplings as cp
# Global Variables
N = 2

# ----------------------------------------
# Lambda System
# ----------------------------------------
class LambdaSystem:
    g = basis(3, 0) # |g>
    f = basis(3, 1) # |f>
    e = basis(3, 2) # |e>

    ge = g * e.dag() # |g><e|
    eg = e * g.dag() # |e><g|

    ef = e * f.dag() # |e><f|
    fe = f * e.dag() # |f><e|

    ee = e * e.dag() # |e><e|
    gg = g * g.dag() # |g><g|
    ff = f * f.dag() # |f><f|

# Creates list of local operators in the full Hilbert space
def local_ops(op):
    id3 = qeye(3)

    ops_list = []
    for i in range(N):
        ops = [id3] * N
        ops[i] = op
        ops_list.append(tensor(ops))
    return ops_list

# Builds collective dissipative jump operators
def build_ops(gmat, op, tol=1e-8):
    evals, evecs = np.linalg.eigh(gmat)
    ops_list = local_ops(op)

    c_ops = []
    for i, val in enumerate(evals):
        if val > tol:
            L_i = sum(evecs[j, i] * ops_list[j] for j in range(N))
            c_ops.append(np.sqrt(2 * val) * L_i)
    return c_ops

# Simulation
def sim(atom, gmat, Omega, Delta, tlist, rho, delta):
    ops_ee = local_ops(atom.ee)
    ops_gg = local_ops(atom.gg)
    ops_ef = local_ops(atom.ef)
    ops_fe = local_ops(atom.fe)

    c_ops = build_ops(gmat, atom.ge)

    e_ops = [c.dag() * c for c in c_ops]
    # e_ops = [sum(ops_gg)]

    Omega2 = Omega[0]
    if Omega[1] == 1:
        Omega2 = Omega[0] * (1 + (delta/Delta))

    H0 = sum(Delta * ops_ee[i] for i in range(N))
    H = QobjEvo([
        H0,
        [-Omega[0]/2 * (ops_ef[0] + ops_fe[0]), 1],
        [-Omega2/2 * ops_ef[1], lambda t: np.exp( 1j * delta * t)],
        [-Omega2/2 * ops_fe[1], lambda t: np.exp(-1j * delta * t)]
        ], args = {})

    opts_me = {"progress_bar":"tqdm", "matrix_form":1, "nsteps":1e6}
    # opts_me = {"progress_bar":"tqdm"}

    me = mesolve(H, rho, tlist, c_ops, e_ops=e_ops, options=opts_me)
    return me

    # opts_mc = {"progress_bar":"tqdm", "nsteps":1e8, "map":"loky", "num_cpus":12}
    # mc = mcsolve(H, rho, tlist, c_ops, e_ops=e_ops, ntraj=100, args=args, options=opts_mc)
    # return mc

# ---------------------------------------------------------------------------
# 3 level -> effective 2 level
# ---------------------------------------------------------------------------
class TwoLevelSystem:
    g = basis(2, 0) # |g>
    f = basis(2, 1) # |f>

    gf = g * f.dag() # |g><f|
    fg = f * g.dag() # |f><g|

    gg = g * g.dag() # |g><g|
    ff = f * f.dag() # |f><f|

def local_ops_elim(op):
    id2 = qeye(2)

    ops_list = []
    for i in range(N):
        ops = [id2] * N
        ops[i] = op
        ops_list.append(tensor(ops))
    return ops_list

def build_ops_elim(atom, gmat, Omega, Delta, tol=1e-8):
    evals, evecs = np.linalg.eigh(gmat)
    ops_list = local_ops_elim(atom.gf)

    # coeff = Omega**2 / (2 * Delta ** 2)
    # c_ops = [np.sqrt(coeff) * op for op in ops_list]
    # return c_ops

    c_ops = []
    for j, op in enumerate(ops_list):
        gamma_j = np.real(gmat[j, j])

        if gamma_j > tol:
            c_j = (
                np.sqrt(2 * gamma_j)
                * (Omega / (2 * Delta))
                * op
            )
            c_ops.append(c_j)

    # for i, val in enumerate(evals):
    #     if val > tol:
    #         L_i = sum(evecs[j, i] * ops_list[j] for j in range(N))
    #         c_ops.append(np.sqrt(2 * val) * (Omega / (2 * Delta)) * L_i)
    return c_ops

def get_ops_elim(atom, gmat, Omega, Delta, observable="emission"):
    c_ops = build_ops_elim(atom, gmat, Omega, Delta)

    if observable == "emission":
        e_ops = [c.dag() * c for c in c_ops]
    elif observable == "population":
        l_ops = local_ops_elim(atom.gf)
        e_ops = [l.dag() * l for l in l_ops]
    return c_ops, e_ops

def sim_elim(atom, gmat, Omega, Delta, tlist, observable="emission"):
    ops_gg = local_ops_elim(atom.gg)
    H = sum((Omega ** 2 / (4 * Delta)) * ops_gg[i] for i in range(N))

    tmp = [atom.f] * N
    rho = tensor(tmp)

    opts = {"progress_bar":"tqdm", "nsteps":1e8}
    c_ops, e_ops = get_ops_elim(atom, gmat, Omega, Delta, observable)
    e_ops = [c.dag() * c for c in c_ops]
    # e_ops = [sum(ops_gg)]

    result = mesolve(H, rho, tlist, c_ops, e_ops=e_ops, options=opts)
    return result

# ----------------------------------------------------
# Main
# ----------------------------------------------------
def main():
    atom = LambdaSystem()
    a2 = TwoLevelSystem()
    g1 = np.ones((N, N), dtype=complex)
    g2 = np.eye(N, dtype=complex)

    Delta = [10, 25, 50, 75, 100, 250]
    Omega = [(.5, 1)]
        
    spacing = [1e-3, 1e-2, 1/50, 1/25, 1/10, 1/5, 1, 2]
    # spacing = [1e-3]

    tmax = 10000
    tlist = np.linspace(0, tmax, tmax)

    tmp = [atom.f] * N
    rho = tensor(tmp)

    errs={}
    errs2={}
    errs3={}
    
    # ----------
    for d in Delta:
        for o in Omega:
            mask = tlist >= 10

            me = sim(atom, g1, o, d, tlist, rho, spacing[0])
            vals = np.sum(me.expect, axis=0)

            meid = sim(atom, g2, o, d, tlist, rho, spacing[0])
            id_vals = np.sum(meid.expect, axis=0)

            elim = sim_elim(a2, g2, o[0], d, tlist)
            elim_vals = np.sum(elim.expect, axis=0)

            error_a = np.abs(vals[mask] - id_vals[mask])
            relative_error_a = error_a / np.abs(id_vals[mask] + 1e-12)
            relative_mae_a = np.trapezoid(relative_error_a,
                                          tlist[mask])/(tlist[mask][-1] - tlist[mask][0])

            error_b = np.abs(vals[mask] - elim_vals[mask])
            relative_error_b = error_b / np.abs(elim_vals[mask] + 1e-12)
            relative_mae_b = np.trapezoid(relative_error_b,
                                          tlist[mask])/(tlist[mask][-1]-tlist[mask][0])

            errs[d] = relative_mae_a
            errs2[d] = relative_mae_b

    x = np.log10(Delta)
    ya = [np.log10(float(a)) for a in errs.values()]
    yb = [np.log10(float(a)) for a in errs2.values()]

    plt.plot(x, ya, 'o-', label={f''})
    # plt.plot(x, yb, 'o-', label={f'elim'})

    m, b = np.polyfit(x, np.array(ya), 1)
    yfit = m * x + b
    plt.plot(x, yfit, '--', label={f'slope: {m:.2f}'})
    plt.xlabel(rf'log10($\Delta$)')
    plt.ylabel(rf'relative mae (log10)')
    plt.title(rf'$\Omega$={Omega[0][0]}, $\delta$={spacing[0]}')
    plt.legend()
    # ----------

    # fig, axes = plt.subplots(
    #     len(Delta), 1,
    #     figsize=(10, 12),
    #     sharex=True
    # )
    # for i, d in enumerate(Delta):
    #     if len(Delta)==1:
    #         ax = axes
    #     else:
    #         ax = axes[i]
    #     for o in Omega:
    #         x = tlist
    #         y = 2 * (1 - np.exp(-1 * (o[0] / (2 * d))**2 * x))
    #         m2 = sim_elim(a2, g2, o[0], d, x)
    #         theory_vals = np.sum(m2.expect, axis=0)
    #
    #         mask = x >= 10
    #         for s in spacing:
    #             mc = sim(atom, g1, o, d, tlist, rho, s)
    #             mc2 = sim(atom, g2, o, d, tlist, rho, s)
    #
    #             sim_vals = np.sum(mc.expect, axis=0)
    #             # Emission
    #             # ax.plot(x, np.log10(sim_vals), label=f'spacing: {s}', linewidth=1.5)
    #             # Population
    #             # ax.plot(x, sim_vals, label=f'spacing: {s}', linewidth=1.5)
    #
    #             # Relative Mean Average Error
    #             error = np.abs(sim_vals[mask] - theory_vals[mask])
    #             relative_error = error / np.abs(theory_vals[mask] + 1e-12)
    #             relative_mae = np.trapezoid(relative_error, x[mask]) / (x[mask][-1] -
    #                                                                     x[mask][0])
    #             errs[s] = relative_mae
    #
    #
    #             sim2_vals = np.sum(mc2.expect, axis=0)
    #             # Relative Mean Average Error
    #             error_b = np.abs(sim2_vals[mask] - theory_vals[mask])
    #             relative_error_b = error_b / np.abs(theory_vals[mask] + 1e-12)
    #             relative_mae_b = np.trapezoid(relative_error_b, x[mask]) / (x[mask][-1] -
    #                                                                     x[mask][0])
    #             errs2[s] = relative_mae_b
    #
    #
    #             error_c = np.abs(sim_vals[mask] - sim2_vals[mask])
    #             relative_error_c = error_c / np.abs(sim2_vals[mask] + 1e-12)
    #             relative_mae_c = np.trapezoid(relative_error_c, x[mask]) / (x[mask][-1] -
    #                                                                     x[mask][0])
    #
    #             errs3[s] = relative_mae_c
    #
    #     # ax.plot(x, y, "--", label="Exponential", linewidth=3.5)
    #     # ax.plot(x, np.log10(theory_vals), "--", label="elim", linewidth=3.5)
    #     # ax.plot(x, theory_vals, "--", label="elim", linewidth=3.5)
    #     # ax.set_title(fr'$\Delta$={d}')
    #     # ax.set_ylabel("pop in g")
    #     # ax.set_ylabel("emission")
    #     # ax.legend()
    # # axes[-1].set_xlabel("Time")
    #
    #         xa = np.log10(spacing)
    #         ya = [np.log10(float(a)) for a in errs.values()]
    #         yb = [np.log10(float(a)) for a in errs2.values()]
    #         yc = [np.log10(float(a)) for a in errs3.values()]
    #
    #         # ax.plot(xa, ya, 'o-', label={f'Omega={o[0]}: compare elim'})
    #         # mask2 = xa <= -1.0
    #         # m1, b1 = np.polyfit(xa[mask2], np.array(ya)[mask2], 1)
    #         # yfit1 = m1 * xa + b1
    #         # ax.plot(xa, yfit1, '--', label={f'slope={m1:.2f} (elim)'})
    #
    #         ax.plot(xa, yc, 'o-', label={f'Omega={o[0]}'})
    #         mask3 = xa <= np.log10(1/25)
    #         m2, b2 = np.polyfit(xa[mask3], np.array(yc)[mask3], 1)
    #         yfit2 = m2 * xa + b2
    #         ax.plot(xa, yfit2, '--', label={f'slope={m2:.2f}'})
    #
    #         # ya = [float(a) for a in errs.values()]
    #         # ax.plot(xa, ya, 'o-', label={f'Omega={o[0]}, correction(t/f)={o[1]}'})
    #         # ax.plot(xa, yb, 'o-', label={f'Omega={o[0]}: id matrix coupling'})
    #
    #         ax.set_title(fr'$\Delta$={d}', fontsize='large')
    #         ax.set_ylabel("relative mae (log10)", fontsize='large')
    #         ax.legend(fontsize='large')
    #         ax.tick_params(axis="both", which="major", labelsize="large")
    # # axes[-1].set_xlabel(r"log10($\delta$)")
    # axes.set_xlabel(r"log10($\delta$)", fontsize='large')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
