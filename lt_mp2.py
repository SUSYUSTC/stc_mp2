#!/usr/bin/env python
# Stage 2b: the exact Laplace-transformed MP2 reference on the same minimax grid as
# the STC run, so that STC errors can be measured against the quadrature they
# actually sample instead of against DF-MP2. In the canonical basis the Laplace
# denominator factorizes per pair, so one pass over V_ij[a,b] = sum_x R_xia R_xjb,
# the DF-MP2 cost, gives J and K for every grid as well as the exact DF-MP2 check.
import os
import sys

print(*sys.argv[1:])
os.environ['CUDA_HOME'] = ''
os.environ['CUDA_PATH'] = ''
os.environ['TORCH_CPP_LOG_LEVEL'] = 'ERROR'

if 'SLURM_JOB_CPUS_PER_NODE' in os.environ:
    nthreads = int(os.environ['SLURM_JOB_CPUS_PER_NODE'])
else:
    nthreads = os.cpu_count()

if 'SLURM_MEM_PER_NODE' in os.environ:
    os.environ['PYSCF_MAX_MEMORY'] = str(int(int(os.environ['SLURM_MEM_PER_NODE']) * 0.9))
else:
    import psutil
    os.environ['PYSCF_MAX_MEMORY'] = str(int(psutil.virtual_memory().available / 1e6 * 0.6))

import argparse

parser = argparse.ArgumentParser(description='exact LT-MP2 reference in the canonical basis')
parser.add_argument('xyzfile', type=str)
parser.add_argument('basis', type=str)
parser.add_argument('-charge', type=int, default=0)
parser.add_argument('-M', nargs='+', type=int, default=[6], help='minimax grid sizes, all evaluated in the same pass')
parser.add_argument('--all_electron', action='store_true',
                    help='correlate the core as well; the frozen core is the default')
parser.add_argument('-nj_block', type=int, default=None, help='occupied j per GEMM; default fits a ~2 GB V block')
parser.add_argument('-verbose', type=int, default=1)
parser.add_argument('--save', action='store_true', help='write ltmp2[_fc]_M<M>.txt under data_MP2/<system>/')
parser.add_argument('-grid_from', type=str, default=None,
                    help='build the minimax grid from the orbital energies of this system (xyz, same basis and charge,\n'
                         'SCF under data_MP2/), e.g. the complex for counterpoise monomers, so that both use one grid')
options = parser.parse_args()
options.frozen_core = not options.all_electron

import time
import numpy as np
import torch
import pyscf
pyscf.lib.logger.TIMER_LEVEL = 4
import pyscf.gto
import pyscf.df

from stc_cc import utils, utils_pyscf
utils.set_num_threads(nthreads)
torch.set_num_threads(nthreads)
utils_pyscf.make_df_eig()

import libstc
import libquad

lt_labels = ['E_mp2_lt', 'E_exchange_lt', 'E_direct_lt']


def ltmp2_path(directory, frozen_core, M, grid_label=None):
    tag = '' if grid_label is None else f'_grid-{grid_label}'
    return os.path.join(directory, f'ltmp2_fc_M{M}{tag}.txt' if frozen_core else f'ltmp2_M{M}{tag}.txt')


basename = os.path.basename(options.xyzfile)
label = basename[:-4] if basename.endswith('.xyz') else basename
directory = libstc.prepared_dir(label, options.basis, options.charge)

libstc.require_file(
    libstc.scf_chk_path(directory),
    f'python scf.py {options.xyzfile} {options.basis} -charge {options.charge} --save')

mol, atom_naux = libstc.build_mol(options.xyzfile, options.basis, options.charge)
ncore = utils_pyscf.get_ncore(mol) if options.frozen_core else 0

rhf = libstc.load_scf(mol, directory)
with_df_ri = libstc.make_ri_df(mol)

nocc0 = mol.nelectron // 2
o = slice(ncore, nocc0)
v = slice(nocc0, None)
Cocc = rhf.mo_coeff[:, o]
Cvir = rhf.mo_coeff[:, v]
eocc = rhf.mo_energy[o]
evir = rhf.mo_energy[v]
nocc = len(eocc)
nvir = len(evir)
naux = with_df_ri.auxmol.nao_nr()

if options.nj_block is None:
    nj_block = max(1, min(nocc, int(2e9 // (nvir * nvir * 8))))
else:
    nj_block = options.nj_block

if options.verbose >= 1:
    libstc.print_value('system', options.xyzfile, flush=True)
    libstc.print_value('basis', options.basis, flush=True)
    libstc.print_value('charge', f'{options.charge:d}', flush=True)
    libstc.print_value('frozen_core', str(options.frozen_core), flush=True)
    libstc.print_value('quadrature_M', ' '.join(str(M) for M in options.M), flush=True)
    libstc.print_value('save', str(options.save), flush=True)
    libstc.print_value('directory', directory, flush=True)
    libstc.print_value('auxbasis_corr', str(with_df_ri.auxbasis), flush=True)
    libstc.print_value('nthreads', f'{nthreads:d}', flush=True)
    libstc.print_value('nocc', f'{nocc:d}', flush=True)
    libstc.print_value('nvir', f'{nvir:d}', flush=True)
    libstc.print_value('naux', f'{naux:d}', flush=True)
    libstc.print_value('nj_block', f'{nj_block:d}', flush=True)
    libstc.print_value('Rov size (MB)', f'{naux * nocc * nvir * 8 / 1024**2:.1f}', flush=True)

# The same grid the STC driver builds in STCLaplaceMP2.get_beta_list: the frozen-core
# occupied and all virtual canonical energies.
Delta_min = 2 * np.min(evir) - 2 * np.max(eocc)
Delta_max = 2 * np.max(evir) - 2 * np.min(eocc)
grid_label = None
if options.grid_from is not None:
    # Grid of another system, e.g. the complex for a counterpoise monomer: the ghost functions
    # give low virtuals that widen the monomer's own range, so its own grid is less accurate
    # where its energy lies and its quadrature error would not cancel against the complex's.
    gbase = os.path.basename(options.grid_from)
    grid_label = gbase[:-4] if gbase.endswith('.xyz') else gbase
    gdir = libstc.prepared_dir(grid_label, options.basis, options.charge)
    gmol, _ = libstc.build_mol(options.grid_from, options.basis, options.charge)
    gncore = utils_pyscf.get_ncore(gmol) if options.frozen_core else 0
    grhf = libstc.load_scf(gmol, gdir)
    gnocc0 = gmol.nelectron // 2
    geocc = grhf.mo_energy[gncore:gnocc0]
    gevir = grhf.mo_energy[gnocc0:]
    libstc.print_value('own_Delta_range', f'{libstc.fe(Delta_min)} {libstc.fe(Delta_max)}', flush=True)
    Delta_min = 2 * np.min(gevir) - 2 * np.max(geocc)
    Delta_max = 2 * np.max(gevir) - 2 * np.min(geocc)
    libstc.print_value('grid_from', options.grid_from, flush=True)
libstc.print_value('Delta_range', f'{libstc.fe(Delta_min)} {libstc.fe(Delta_max)}', flush=True)
grids = {}
for M in options.M:
    grids[M], error = libquad.get_minimax_quadrature(Delta_min, Delta_max, M)
    libstc.print_value(f'quadrature_minimax_error_M{M}', libstc.fe(error), flush=True)
    for beta, weight in grids[M]:
        libstc.print_value(f'grid_M{M}', f'{libstc.fe(beta)} {libstc.fe(weight)}', flush=True)

t0 = time.perf_counter()
store = libstc.get_DF_ov_blockwise(with_df_ri, Cocc, Cvir)
R = np.empty((naux, nocc, nvir))
for x0 in range(0, naux, 256):
    x1 = min(x0 + 256, naux)
    R[x0:x1] = store[x0:x1]
store.close()
store = None
libstc.print_time_value('time_DF_transform', time.perf_counter() - t0, flush=True)

# u_ia = exp(-beta (e_a - e_i)) per grid point; the pair denominator is u_ia u_jb.
# All grids are stacked along one beta axis so the reductions below are GEMMs. The
# weight goes onto u_i only.
beta_all = np.array([beta for M in options.M for beta, weight in grids[M]])
weight_all = np.array([weight for M in options.M for beta, weight in grids[M]])
U = torch.from_numpy(np.exp(-beta_all[:, None, None] * (evir[None, None, :] - eocc[None, :, None])))
Uw = U * torch.from_numpy(weight_all)[:, None, None]
nbeta = len(beta_all)
J_beta = torch.zeros(nbeta, dtype=U.dtype)
K_beta = torch.zeros(nbeta, dtype=U.dtype)
J_df = 0.0
K_df = 0.0
evir_t = torch.from_numpy(evir)

t0 = time.perf_counter()
time_gemm = 0.0
for i in range(nocc):
    # V[a, j, b] = sum_x R_xia R_xjb over j <= i. Both operands are strided views of
    # the resident xia array, which BLAS takes directly through the leading dimension.
    RiT = R[:, i, :].T
    for j0 in range(0, i + 1, nj_block):
        j1 = min(j0 + nj_block, i + 1)
        nj = j1 - j0
        t1 = time.perf_counter()
        V = torch.from_numpy((RiT @ R[:, j0:j1, :].reshape((naux, nj * nvir))).reshape((nvir, nj, nvir)))
        time_gemm += time.perf_counter() - t1
        # (ij) and (ji) give the same contribution, counted once here for i != j.
        sym = torch.full((nj, ), 2.0, dtype=V.dtype)
        if j1 == i + 1:
            sym[-1] = 1.0
        W = V * V
        X = V * V.permute(2, 1, 0)
        Delta = evir_t[:, None, None] + (evir_t[None, None, :] - torch.from_numpy(eocc[j0:j1])[None, :, None]) - eocc[i]
        J_df += torch.einsum('ajb,ajb,j->', W, 1 / Delta, sym).item()
        K_df += torch.einsum('ajb,ajb,j->', X, 1 / Delta, sym).item()
        # T[k, j, b] = sum_a Uw_k,ia W[a, j, b], then contract with U_k,jb.
        Uj = U[:, j0:j1] * sym[None, :, None]
        T = (Uw[:, i] @ W.reshape((nvir, nj * nvir))).reshape((nbeta, nj, nvir))
        J_beta += torch.einsum('kjb,kjb->k', T, Uj)
        T = (Uw[:, i] @ X.reshape((nvir, nj * nvir))).reshape((nbeta, nj, nvir))
        K_beta += torch.einsum('kjb,kjb->k', T, Uj)
    if options.verbose >= 2 or (options.verbose >= 1 and (i + 1) % max(1, nocc // 10) == 0):
        libstc.print_value('progress_i', f'{i + 1:d}/{nocc:d} {time.perf_counter() - t0:.1f}s', flush=True)
time_pairs = time.perf_counter() - t0
libstc.print_time_value('time_pair_gemm', time_gemm, flush=True)
libstc.print_time_value('time_pairs', time_pairs, flush=True)
gemm_flops = 2.0 * naux * nvir * nvir * nocc * (nocc + 1) / 2
libstc.print_value('pair_gemm_GFLOPs', f'{gemm_flops / time_gemm / 1e9:.1f}', flush=True)

print('', flush=True)
libstc.print_value('E_mp2_df', libstc.fe(K_df - 2 * J_df), flush=True)
libstc.print_value('E_exchange_df', libstc.fe(K_df), flush=True)
libstc.print_value('E_direct_df', libstc.fe(J_df), flush=True)
dfmp2_file = libstc.dfmp2_path(directory, options.frozen_core)
if os.path.exists(dfmp2_file):
    values = {}
    for line in open(dfmp2_file):
        parts = line.split()
        if len(parts) == 2:
            values[parts[0]] = float(parts[1])
    libstc.print_value('E_exchange_pyscf', libstc.fe(values['E_exchange_pyscf']), flush=True)
    libstc.print_value('E_direct_pyscf', libstc.fe(values['E_direct_pyscf']), flush=True)
    libstc.print_value('E_exchange_df_minus_pyscf', libstc.fe(K_df - values['E_exchange_pyscf']), flush=True)
    libstc.print_value('E_direct_df_minus_pyscf', libstc.fe(J_df - values['E_direct_pyscf']), flush=True)

k0 = 0
for M in options.M:
    print('', flush=True)
    J_lt = J_beta[k0:k0 + M].numpy()
    K_lt = K_beta[k0:k0 + M].numpy()
    k0 += M
    for k, (beta, weight) in enumerate(grids[M]):
        libstc.print_value(f'beta_M{M}', f'{libstc.fe(beta)} J {libstc.fe(J_lt[k])} K {libstc.fe(K_lt[k])}', flush=True)
    J = np.sum(J_lt)
    K = np.sum(K_lt)
    energies = [K - 2 * J, K, J]
    for name, value in zip(lt_labels, energies):
        libstc.print_value(f'{name}_M{M}', libstc.fe(value), flush=True)
    libstc.print_value(f'E_exchange_lt_minus_df_M{M}', libstc.fe(K - K_df), flush=True)
    libstc.print_value(f'E_direct_lt_minus_df_M{M}', libstc.fe(J - J_df), flush=True)
    if options.save:
        path = ltmp2_path(directory, options.frozen_core, M, grid_label)
        with open(path, 'w') as f:
            for name, value in zip(lt_labels, energies):
                f.write(f'{name:28s} {libstc.fe(value)}\n')
        libstc.print_value('ltmp2_file', path, flush=True)
