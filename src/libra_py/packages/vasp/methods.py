# *********************************************************************************
# * Copyright (C) 2026 Diana M. Castaneda Bagatella, Dil K. Limbu,
# *                    Farnaz A. Shakib
# *
# * This file is designed for integration with the Libra code
# * (https://github.com/Quantum-Dynamics-Hub/libra-code) and distributed under
# * the terms of the GNU General Public License as published by the Free Software
# * Foundation, either version 3 of the License, or (at your option) any later
# * version.
# *
# * This module is distributed in the hope that it will be useful, but WITHOUT
# * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# * FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
# *********************************************************************************
"""
.. module:: methods
   :platform: Unix, Windows
   :synopsis: This module implements functions for interfacing VASP periodic DFT
       calculations with Libra's Non-Adiabatic Molecular Dynamics (NBRA-TSH)
       workflows. It covers all pre-FSSH stages: AIMD snapshot extraction,
       single-point input/SLURM job-array generation, condensed in-memory
       evaluation of time-overlap matrices (S_ij), non-adiabatic couplings (NACs),
       and adiabatic vibronic Hamiltonians (H_vib), active-space band indexing
       from OUTCAR, and loading into Libra C++ CMATRIX objects.

.. moduleauthor:: Diana M. Castaneda Bagatella, Dil K. Limbu, Farnaz A. Shakib
"""

import glob
import os
import re
import sys
import numpy as np
import scipy.sparse as sp

# Optional Libra core imports (graceful fallback allows standalone pre-processing)
try:
    from liblibra_core import CMATRIX
    import util.libutil as comn
    from libra_py import units
    HAS_LIBRA = True
    FS2AU = units.fs2au
    EV2HA = 1.0 / units.au2ev
except ImportError:
    HAS_LIBRA = False
    FS2AU = 41.341374575751   # 1 fs in atomic units of time
    EV2HA = 1.0 / 27.211386245988  # 1 eV in Hartree


def _check_input(params, default_params, critical_params):
    """Internal helper mirroring ``util.libutil.check_input`` for standalone use.

    Args:
        params (dict): User-provided parameter dictionary (modified in-place).
        default_params (dict): Default values for optional parameters.
        critical_params (list of str): Keys that must be present in ``params``.

    Returns:
        dict: Validated parameter dictionary.
    """
    if HAS_LIBRA:
        comn.check_input(params, default_params, critical_params)
        return params

    for key in critical_params:
        if key not in params:
            raise KeyError(f"Critical parameter '{key}' is missing from params.")
    for key, val in default_params.items():
        if key not in params:
            params[key] = val
    return params


# =================================================================================
# 1. UTILITY & DIRECTORY DISCOVERY HELPERS
# =================================================================================

def snap_dir_name(step, ndigits_pad=3, prefix="snap_"):
    """Formats a snapshot directory name with zero-padded indices.

    Args:
        step (int): Zero-based snapshot index.
        ndigits_pad (int): Minimum number of digits for zero-padding (default: 3).
        prefix (str): Directory name prefix (default: ``"snap_"``).

    Returns:
        str: Formatted directory name (e.g., ``"snap_000"``).
    """
    return f"{prefix}{step:0{ndigits_pad}d}"


def discover_structures(base_dir=".", required_file=None):
    """Dynamically discovers structure subdirectories without hardcoded names.

    Args:
        base_dir (str): Parent directory to scan (default: ``"."``).
        required_file (str or None): Optional relative file or folder that must
            exist inside each candidate directory (e.g., ``"XDATCAR"`` or
            ``"snap_000"``).

    Returns:
        list of str: Sorted list of discovered structure directory names.
    """
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(f"Base directory does not exist: {base_dir}")

    structures = []
    for entry in sorted(os.listdir(base_dir)):
        full_path = os.path.join(base_dir, entry)
        if not os.path.isdir(full_path):
            continue
        if required_file is not None:
            if not os.path.exists(os.path.join(full_path, required_file)):
                continue
        structures.append(entry)
    return structures


# =================================================================================
# 2. STEP 1: AIMD TRAJECTORY EXTRACTION (XDATCAR -> POSCAR SNAPSHOTS)
# =================================================================================

def extract_xdatcar_snapshots(params):
    """Extracts equilibrated nuclear geometries from a VASP ``XDATCAR`` trajectory.

    Reads a VASP AIMD trajectory using ASE and writes isolated ``POSCAR`` files
    into ``<output_dir>/snap_XXX/`` subdirectories for subsequent single-point
    wavefunction calculations.

    Args:
        params (dict): Control parameters:
            * **xdatcar_file** (`str`, critical): Path to the VASP ``XDATCAR`` file.
            * **output_dir** (`str`, default: ``"."``): Directory where snapshot
              folders will be created.
            * **n_snapshots** (`int`, default: ``1000``): Number of final
              equilibrated frames to extract (used when ``slice_index`` is None).
            * **slice_index** (`str` or None, default: ``None``): Explicit ASE
              slice string (e.g., ``"-1000:"`` or ``"1000:2000:1"``). Overrides
              ``n_snapshots`` if provided.
            * **ndigits_pad** (`int`, default: ``3``): Zero-padding width for
              snapshot folder indices.
            * **prefix** (`str`, default: ``"snap_"``): Snapshot folder prefix.

    Returns:
        int: Total number of snapshots written to disk.
    """
    try:
        from ase.io import read, write
    except ImportError as exc:
        raise ImportError(
            "ASE is required for extract_xdatcar_snapshots(). "
            "Install it via 'conda install -c conda-forge ase'."
        ) from exc

    critical_params = ["xdatcar_file"]
    default_params = {
        "output_dir": ".",
        "n_snapshots": 1000,
        "slice_index": None,
        "ndigits_pad": 3,
        "prefix": "snap_",
    }
    _check_input(params, default_params, critical_params)

    xdatcar_file = params["xdatcar_file"]
    if not os.path.exists(xdatcar_file):
        raise FileNotFoundError(f"XDATCAR file not found: {xdatcar_file}")

    slice_str = params["slice_index"]
    if slice_str is None:
        slice_str = f"-{int(params['n_snapshots'])}:"

    os.makedirs(params["output_dir"], exist_ok=True)
    trajectory = read(xdatcar_file, index=slice_str)

    for i, atoms in enumerate(trajectory):
        folder = os.path.join(
            params["output_dir"],
            snap_dir_name(i, params["ndigits_pad"], params["prefix"]),
        )
        os.makedirs(folder, exist_ok=True)
        write(os.path.join(folder, "POSCAR"), atoms, format="vasp")

    return len(trajectory)


# =================================================================================
# 3. STEP 2: SINGLE-POINT INPUT GENERATION & SLURM JOB ARRAY DISTRIBUTION
# =================================================================================

def generate_kpoints_gamma(output_path="KPOINTS_SP"):
    """Writes a Gamma-point-only VASP ``KPOINTS`` file for NBRA single-point runs.

    Args:
        output_path (str): Destination file path (default: ``"KPOINTS_SP"``).

    Returns:
        str: Path to the generated ``KPOINTS`` file.
    """
    content = (
        "Gamma-point only\n"
        "0\n"
        "Gamma\n"
        "1 1 1\n"
        "0 0 0\n"
    )
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return output_path


def vasp_input_static(params):
    """Generates a VASP ``INCAR`` file configured for single-point ``WAVECAR`` output.

    Forces ``IBRION = -1``, ``NSW = 0``, ``ISYM = 0`` (to prevent symmetry-induced
    orbital mixing between consecutive MD frames), ``LWAVE = .TRUE.``, and
    ``LCHARG = .FALSE.``. Can either patch a user-supplied template ``INCAR`` or
    build a clean ``INCAR`` from scratch.

    Args:
        params (dict): Control parameters:
            * **output_path** (`str`, default: ``"INCAR_SP"``): Output file path.
            * **template_incar** (`str` or None, default: ``None``): Optional path
              to an existing ``INCAR`` template to adapt.
            * **encut** (`float`, default: ``500``): Plane-wave cutoff energy (eV).
            * **ediff** (`str`, default: ``"1E-06"``): Electronic SCF tolerance.
            * **nelm** (`int`, default: ``100``): Max electronic SCF iterations.
            * **ismear** (`int`, default: ``0``): Smearing method (0 = Gaussian).
            * **sigma** (`float`, default: ``0.05``): Smearing width (eV).
            * **algo** (`str`, default: ``"Normal"``): Electronic minimization algorithm.
            * **ncore** (`int`, default: ``8``): Number of cores per orbital.
            * **extra_tags** (`dict`, default: ``{}``): Additional VASP INCAR tags
              (e.g., ``{"IVDW": 11, "LDAU": ".TRUE.", "MAGMOM": "..."}``).

    Returns:
        str: Path to the generated ``INCAR`` file.
    """
    critical_params = []
    default_params = {
        "output_path": "INCAR_SP",
        "template_incar": None,
        "encut": 500,
        "ediff": "1E-06",
        "nelm": 100,
        "ismear": 0,
        "sigma": 0.05,
        "algo": "Normal",
        "ncore": 8,
        "extra_tags": {},
    }
    _check_input(params, default_params, critical_params)

    mandatory_sp_tags = {
        "ISTART": "0",
        "ICHARG": "2",
        "ISYM": "0",
        "IBRION": "-1",
        "NSW": "0",
        "LWAVE": ".TRUE.",
        "LCHARG": ".FALSE.",
    }

    if params["template_incar"] is not None:
        with open(params["template_incar"], "r", encoding="utf-8") as fh:
            lines = fh.readlines()

        all_overrides = {**mandatory_sp_tags, **params["extra_tags"]}
        updated_keys = set()
        new_lines = []
        for line in lines:
            stripped = line.strip()
            replaced = False
            for key, val in all_overrides.items():
                if re.match(rf"^{key}\s*=", stripped, flags=re.IGNORECASE):
                    new_lines.append(f"{key} = {val}\n")
                    updated_keys.add(key)
                    replaced = True
                    break
            if not replaced:
                new_lines.append(line)

        new_lines.append("\n! --- LIBRA SINGLE-POINT OVERRIDES ---\n")
        for key, val in all_overrides.items():
            if key not in updated_keys:
                new_lines.append(f"{key} = {val}\n")

        with open(params["output_path"], "w", encoding="utf-8") as fh:
            fh.writelines(new_lines)
        return params["output_path"]

    lines = [
        "! Global Parameters\n",
        "ISTART = 0\n",
        "ICHARG = 2\n",
        "LREAL  = Auto\n",
        f"ENCUT  = {params['encut']}\n",
        "PREC   = Normal\n",
        f"ISMEAR = {params['ismear']}\n",
        f"SIGMA  = {params['sigma']}\n",
        "ISYM   = 0\n\n",
        "! Electronic Relaxation\n",
        f"NELM   = {params['nelm']}\n",
        f"EDIFF  = {params['ediff']}\n",
        f"ALGO   = {params['algo']}\n",
        f"NCORE  = {params['ncore']}\n\n",
        "! Single-Point Settings for Libra\n",
        "IBRION = -1\n",
        "NSW    = 0\n",
        "LWAVE  = .TRUE.\n",
        "LCHARG = .FALSE.\n",
    ]

    if params["extra_tags"]:
        lines.append("\n! System-Specific Parameters\n")
        for key, val in params["extra_tags"].items():
            lines.append(f"{key} = {val}\n")

    with open(params["output_path"], "w", encoding="utf-8") as fh:
        fh.writelines(lines)
    return params["output_path"]


def vasp_distribute_slurm(params):
    """Generates a throttled SLURM Job Array script for VASP single-point runs.

    Distributes single-point wavefunction calculations across snapshot folders
    ``snap_XXX/`` using a single SLURM array job with concurrency throttling to
    prevent HPC scheduler and filesystem saturation.

    Args:
        params (dict): Control parameters:
            * **struct_dir** (`str`, critical): Path to the structure directory
              containing ``snap_XXX/`` folders.
            * **potcar_path** (`str`, critical): Path to the ``POTCAR`` file.
            * **incar_path** (`str`, critical): Path to the single-point ``INCAR``.
            * **kpoints_path** (`str`, critical): Path to the ``KPOINTS`` file.
            * **vasp_exe** (`str`, critical): Full path or command for ``vasp_std``.
            * **output_script** (`str`, default: ``"submit_sp.sh"``): Output script path.
            * **job_name** (`str`, default: ``"VASP_SP"``): SLURM job name.
            * **istep** (`int`, default: ``0``): First snapshot index.
            * **fstep** (`int`, default: ``999``): Last snapshot index (inclusive).
            * **max_concurrent** (`int`, default: ``20``): Max concurrent array tasks.
            * **nodes** (`int`, default: ``1``): Nodes per task.
            * **ntasks_per_node** (`int`, default: ``32``): MPI ranks per node.
            * **mem_per_cpu** (`str`, default: ``"2000M"``): Memory per CPU.
            * **time_limit** (`str`, default: ``"12:00:00"``): Walltime per task.
            * **partition** (`str`, default: ``"general"``): SLURM partition.
            * **account** (`str`, default: ``""``): Optional SLURM account.
            * **qos** (`str`, default: ``""``): Optional SLURM QoS.
            * **module_commands** (`list of str`, default: ``[]``): Cluster module
              load commands.
            * **mpi_launcher** (`str`, default: ``"mpirun -np $SLURM_NTASKS"``):
              MPI launch command.
            * **ndigits_pad** (`int`, default: ``3``): Zero-padding width.

    Returns:
        str: Path to the generated SLURM submission script.
    """
    critical_params = [
        "struct_dir",
        "potcar_path",
        "incar_path",
        "kpoints_path",
        "vasp_exe",
    ]
    default_params = {
        "output_script": "submit_sp.sh",
        "job_name": "VASP_SP",
        "istep": 0,
        "fstep": 999,
        "max_concurrent": 20,
        "nodes": 1,
        "ntasks_per_node": 32,
        "mem_per_cpu": "2000M",
        "time_limit": "12:00:00",
        "partition": "general",
        "account": "",
        "qos": "",
        "module_commands": [],
        "mpi_launcher": "mpirun -np $SLURM_NTASKS",
        "ndigits_pad": 3,
    }
    _check_input(params, default_params, critical_params)

    header = [
        "#!/bin/bash\n",
        f"#SBATCH --job-name={params['job_name']}\n",
        f"#SBATCH --array={params['istep']}-{params['fstep']}%{params['max_concurrent']}\n",
        f"#SBATCH --nodes={params['nodes']}\n",
        f"#SBATCH --ntasks-per-node={params['ntasks_per_node']}\n",
        f"#SBATCH --mem-per-cpu={params['mem_per_cpu']}\n",
        f"#SBATCH --time={params['time_limit']}\n",
        f"#SBATCH --partition={params['partition']}\n",
    ]
    if params["account"]:
        header.append(f"#SBATCH --account={params['account']}\n")
    if params["qos"]:
        header.append(f"#SBATCH --qos={params['qos']}\n")

    body = ["\n"]
    for cmd in params["module_commands"]:
        body.append(f"{cmd}\n")

    struct_abs = os.path.abspath(params["struct_dir"])
    potcar_abs = os.path.abspath(params["potcar_path"])
    incar_abs = os.path.abspath(params["incar_path"])
    kpoints_abs = os.path.abspath(params["kpoints_path"])
    pad = int(params["ndigits_pad"])

    body.extend([
        f"\nSNAP_ID=$(printf \"%0{pad}d\" $SLURM_ARRAY_TASK_ID)\n",
        f"WORK_DIR=\"{struct_abs}/snap_${{SNAP_ID}}\"\n",
        "cd \"$WORK_DIR\" || exit 1\n\n",
        f"cp \"{potcar_abs}\" ./POTCAR\n",
        f"cp \"{incar_abs}\" ./INCAR\n",
        f"cp \"{kpoints_abs}\" ./KPOINTS\n\n",
        f"{params['mpi_launcher']} {params['vasp_exe']} > vasp.out\n",
    ])

    with open(params["output_script"], "w", encoding="utf-8") as fh:
        fh.writelines(header + body)
    os.chmod(params["output_script"], 0o755)
    return params["output_script"]


def verify_wavecars(struct_dir, expected_count=None, prefix="snap_"):
    """Verifies that ``WAVECAR`` files exist and are non-empty across snapshots.

    Args:
        struct_dir (str): Structure directory containing ``snap_XXX/`` folders.
        expected_count (int or None): Optional expected number of snapshots.
        prefix (str): Snapshot directory prefix (default: ``"snap_"``).

    Returns:
        tuple: ``(valid_count, missing_steps)`` where ``valid_count`` is the
        number of non-empty ``WAVECAR`` files found and ``missing_steps`` is a
        list of snapshot directory names missing a valid ``WAVECAR``.
    """
    snap_dirs = sorted(
        glob.glob(os.path.join(struct_dir, f"{prefix}*")),
        key=lambda x: int(re.search(rf"{re.escape(prefix)}(\d+)", x).group(1)),
    )

    valid_count = 0
    missing = []
    for sdir in snap_dirs:
        wfc_path = os.path.join(sdir, "WAVECAR")
        if os.path.isfile(wfc_path) and os.path.getsize(wfc_path) > 0:
            valid_count += 1
        else:
            missing.append(os.path.basename(sdir))

    if expected_count is not None and valid_count != expected_count:
        print(
            f"[WARNING] {struct_dir}: found {valid_count}/{expected_count} "
            f"valid WAVECAR files. Missing/empty: {len(missing)}"
        )
    return valid_count, missing


# =================================================================================
# 4. STEP 3: CONDENSED OVERLAP, NAC, AND VIBRONIC HAMILTONIAN COMPUTATION
# =================================================================================

def read_vasp_energies_and_overlaps(wfc_t0, wfc_t1, bmin, bmax, ispin=1, ikpt=1):
    """Computes Kohn-Sham eigenvalues and time-overlap matrix S_ij in memory.

    Evaluates :math:`S_{ij}(t, t+\\Delta t) = \\langle \\Psi_i(t) | \\Psi_j(t+\\Delta t) \\rangle`
    from plane-wave coefficients parsed by ``pyvaspwfc`` for constant-volume
    (NVT) trajectories where the G-vector basis is preserved across adjacent
    steps.

    Args:
        wfc_t0 (vaspwfc): Loaded ``pyvaspwfc.vaspwfc`` object at step ``t``.
        wfc_t1 (vaspwfc): Loaded ``pyvaspwfc.vaspwfc`` object at step ``t + dt``.
        bmin (int): 1-based minimum Kohn-Sham band index in the active space.
        bmax (int): 1-based maximum Kohn-Sham band index in the active space
            (inclusive).
        ispin (int): 1-based spin channel index (1 = alpha, 2 = beta; default: 1).
        ikpt (int): 1-based k-point index (default: 1, Gamma point).

    Returns:
        tuple: ``(E_t0, E_t1, S_ij)`` where:
            * **E_t0** (`1D np.ndarray`): Eigenvalues at step ``t`` in eV.
            * **E_t1** (`1D np.ndarray`): Eigenvalues at step ``t + dt`` in eV.
            * **S_ij** (`2D complex np.ndarray`): ``(N, N)`` time-overlap matrix.
    """
    n_states = bmax - bmin + 1
    bands = range(bmin, bmax + 1)

    E_t0 = np.array(
        [wfc_t0._bands[ispin - 1][ikpt - 1][b - 1] for b in bands], dtype=float
    )
    E_t1 = np.array(
        [wfc_t1._bands[ispin - 1][ikpt - 1][b - 1] for b in bands], dtype=float
    )

    # Read plane-wave coefficients once per band (O(2N) reads instead of O(N^2))
    coeffs_t0 = [
        wfc_t0.readBandCoeff(ispin=ispin, ikpt=ikpt, iband=b) for b in bands
    ]
    coeffs_t1 = [
        wfc_t1.readBandCoeff(ispin=ispin, ikpt=ikpt, iband=b) for b in bands
    ]

    S_ij = np.zeros((n_states, n_states), dtype=np.complex128)
    for i in range(n_states):
        c0 = coeffs_t0[i]
        for j in range(n_states):
            c1 = coeffs_t1[j]
            min_len = min(len(c0), len(c1))
            S_ij[i, j] = np.vdot(c0[:min_len], c1[:min_len])

    return E_t0, E_t1, S_ij


def compute_nac_and_hvib(E_t0, E_t1, S_ij, dt_fs):
    """Builds the anti-Hermitian NAC matrix and Hermitian vibronic Hamiltonian.

    Uses the Hammes-Schiffer-Tully (HST) finite-difference approximation:

    .. math::
        d_{ij}\\left(t + \\frac{\\Delta t}{2}\\right) =
        \\frac{S_{ij}(t, t+\\Delta t) - S_{ji}^*(t, t+\\Delta t)}{2 \\Delta t}

    and constructs the adiabatic vibronic Hamiltonian in atomic units (Hartree):

    .. math::
        H^{\\text{vib}}_{ij}\\left(t + \\frac{\\Delta t}{2}\\right) =
        \\delta_{ij} \\frac{E_i(t) + E_i(t+\\Delta t)}{2} - i\\, d_{ij}

    Args:
        E_t0 (1D np.ndarray): Kohn-Sham energies at step ``t`` in eV.
        E_t1 (1D np.ndarray): Kohn-Sham energies at step ``t + dt`` in eV.
        S_ij (2D complex np.ndarray): Time-overlap matrix between ``t`` and ``t + dt``.
        dt_fs (float): Nuclear MD time step in femtoseconds (VASP ``POTIM``).

    Returns:
        tuple: ``(NAC, H_vib)`` where:
            * **NAC** (`2D complex np.ndarray`): Anti-Hermitian NAC matrix in a.u.
            * **H_vib** (`2D complex np.ndarray`): Hermitian vibronic Hamiltonian in Ha.
    """
    dt_au = float(dt_fs) * FS2AU
    E_mid_ha = 0.5 * (E_t0 + E_t1) * EV2HA

    NAC = (S_ij - np.conj(S_ij.T)) / (2.0 * dt_au)
    H_vib = -1j * NAC
    np.fill_diagonal(H_vib, E_mid_ha)
    np.fill_diagonal(NAC, 0.0 + 0.0j)

    return NAC, H_vib


def run_vasp_nbra_step2_3(params):
    """Condensed NBRA Step 2 + Step 3 driver for VASP ``WAVECAR`` trajectories.

    Sequentially parses adjacent ``WAVECAR`` pairs in RAM (avoiding intermediate
    plane-wave disk writes), computes eigenvalues, time-overlaps ``S_ij``,
    HST non-adiabatic couplings ``NAC``, and adiabatic vibronic Hamiltonians
    ``H_vib``, and saves compact active-space matrices to ``res_dir``.

    Args:
        params (dict): Control parameters:
            * **struct_dir** (`str`, critical): Directory containing ``snap_XXX/``.
            * **bmin** (`int`, critical): 1-based lower band index of active space.
            * **bmax** (`int`, critical): 1-based upper band index (inclusive).
            * **dt** (`float`, default: ``1.0``): AIMD time step in fs (``POTIM``).
            * **ispin** (`int`, default: ``1``): 1-based spin index.
            * **ikpt** (`int`, default: ``1``): 1-based k-point index.
            * **res_dir** (`str` or None, default: ``None``): Output directory
              (defaults to ``<struct_dir>/res``).
            * **pyvaspwfc_path** (`str` or None, default: ``None``): Optional path
              to append to ``sys.path`` if ``pyvaspwfc`` is not installed globally.
            * **save_ascii** (`bool`, default: ``True``): Save ``E_*.txt``,
              ``S_*_re/im``, and ``hvib_*_re/im`` text files.
            * **save_npz** (`bool`, default: ``False``): Also save Libra-style
              sparse ``.npz`` files (``St_ks_*.npz``, ``Hvib_ks_*.npz``).
            * **prefix** (`str`, default: ``"snap_"``): Snapshot folder prefix.
            * **print_freq** (`int`, default: ``10``): Progress logging interval.

    Returns:
        dict: Summary containing ``nsteps``, ``nstates``, ``bmin``, ``bmax``, and
        ``res_dir``.
    """
    critical_params = ["struct_dir", "bmin", "bmax"]
    default_params = {
        "dt": 1.0,
        "ispin": 1,
        "ikpt": 1,
        "res_dir": None,
        "pyvaspwfc_path": None,
        "save_ascii": True,
        "save_npz": False,
        "prefix": "snap_",
        "print_freq": 10,
    }
    _check_input(params, default_params, critical_params)

    if params["pyvaspwfc_path"] is not None:
        if params["pyvaspwfc_path"] not in sys.path:
            sys.path.append(params["pyvaspwfc_path"])

    try:
        from vaspwfc import vaspwfc
    except ImportError as exc:
        raise ImportError(
            "pyvaspwfc is required for run_vasp_nbra_step2_3(). "
            "Clone https://github.com/QijingZheng/pyvaspwfc and provide "
            "'pyvaspwfc_path' in params."
        ) from exc

    struct_dir = params["struct_dir"]
    res_dir = params["res_dir"] or os.path.join(struct_dir, "res")
    os.makedirs(res_dir, exist_ok=True)

    prefix = params["prefix"]
    snap_dirs = sorted(
        glob.glob(os.path.join(struct_dir, f"{prefix}*")),
        key=lambda x: int(re.search(rf"{re.escape(prefix)}(\d+)", x).group(1)),
    )
    if len(snap_dirs) < 2:
        raise RuntimeError(
            f"At least 2 snapshot directories are required in {struct_dir}."
        )

    num_steps = len(snap_dirs) - 1
    bmin = int(params["bmin"])
    bmax_req = int(params["bmax"])
    bmax = None
    n_states = None

    for i in range(num_steps):
        wfc_t0 = vaspwfc(os.path.join(snap_dirs[i], "WAVECAR"))
        wfc_t1 = vaspwfc(os.path.join(snap_dirs[i + 1], "WAVECAR"))

        if bmax is None:
            bmax = min(bmax_req, wfc_t0._nbands)
            n_states = bmax - bmin + 1
            print(
                f"[VASP-Libra] Active window: bands {bmin}..{bmax} "
                f"(NSTATES = {n_states}, NSTEPS = {num_steps})"
            )

        E_t0, E_t1, S_ij = read_vasp_energies_and_overlaps(
            wfc_t0, wfc_t1, bmin, bmax, params["ispin"], params["ikpt"]
        )
        _, H_vib = compute_nac_and_hvib(E_t0, E_t1, S_ij, params["dt"])

        if params["save_ascii"]:
            np.savetxt(os.path.join(res_dir, f"E_{i}.txt"), E_t0, fmt="%18.10e")
            if i == num_steps - 1:
                np.savetxt(
                    os.path.join(res_dir, f"E_{i + 1}.txt"), E_t1, fmt="%18.10e"
                )
            np.savetxt(
                os.path.join(res_dir, f"S_{i}_{i + 1}_re"), S_ij.real, fmt="%18.10e"
            )
            np.savetxt(
                os.path.join(res_dir, f"S_{i}_{i + 1}_im"), S_ij.imag, fmt="%18.10e"
            )
            np.savetxt(
                os.path.join(res_dir, f"hvib_{i}_re"), H_vib.real, fmt="%18.10e"
            )
            np.savetxt(
                os.path.join(res_dir, f"hvib_{i}_im"), H_vib.imag, fmt="%18.10e"
            )

        if params["save_npz"]:
            sp.save_npz(
                os.path.join(res_dir, f"St_ks_{i}.npz"), sp.csc_matrix(S_ij)
            )
            sp.save_npz(
                os.path.join(res_dir, f"Hvib_ks_{i}.npz"), sp.csc_matrix(H_vib)
            )

        if params["print_freq"] > 0 and (
            i % params["print_freq"] == 0 or i == num_steps - 1
        ):
            print(f"  Processed step {i + 1}/{num_steps}")

    return {
        "nsteps": num_steps,
        "nstates": n_states,
        "bmin": bmin,
        "bmax": bmax,
        "res_dir": res_dir,
    }


# =================================================================================
# 5. PRE-STEP 4: OUTCAR BAND INDEXING, VERIFICATION & LIBRA CMATRIX LOADER
# =================================================================================

def read_vasp_outcar_info(outcar_file, bmin=None, bmax=None):
    """Parses VASP ``OUTCAR`` to extract ``NELECT``, VBM index, and band occupations.

    Assists users in mapping absolute 1-based VASP Kohn-Sham band indices to
    Libra's 0-based active-space index ``ISTATE = target_band - bmin``.

    Args:
        outcar_file (str): Path to a converged VASP ``OUTCAR`` (e.g., ``snap_000/OUTCAR``).
        bmin (int or None): Optional 1-based lower band index to filter output.
        bmax (int or None): Optional 1-based upper band index to filter output.

    Returns:
        dict: Dictionary containing:
            * **nelect** (`float` or None): Total number of valence electrons.
            * **vbm_band_closed_shell** (`int` or None): ``int(nelect // 2)``
              (exact VBM band index for closed-shell ``ISPIN=1`` systems).
            * **bands** (`list of dict`): Parsed band entries with keys
              ``band``, ``energy_ev``, ``occupation``, and (if ``bmin`` is set)
              ``libra_index``.
    """
    if not os.path.isfile(outcar_file):
        raise FileNotFoundError(f"OUTCAR file not found: {outcar_file}")

    nelect = None
    bands = []
    in_band_block = False

    with open(outcar_file, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if nelect is None and "NELECT" in line:
                match = re.search(r"NELECT\s*=\s*([0-9.+-Ee]+)", line)
                if match:
                    nelect = float(match.group(1))

            if "band No." in line and "band energies" in line and "occupation" in line:
                in_band_block = True
                bands = []  # Keep the final converged SCF block
                continue

            if in_band_block:
                parts = line.split()
                if len(parts) == 3:
                    try:
                        band_idx = int(parts[0])
                        energy = float(parts[1])
                        occ = float(parts[2])
                        if (bmin is None or band_idx >= bmin) and (
                            bmax is None or band_idx <= bmax
                        ):
                            entry = {
                                "band": band_idx,
                                "energy_ev": energy,
                                "occupation": occ,
                            }
                            if bmin is not None:
                                entry["libra_index"] = band_idx - bmin
                            bands.append(entry)
                    except ValueError:
                        in_band_block = False
                else:
                    in_band_block = False

    vbm_closed = int(round(nelect / 2.0)) if nelect is not None else None
    return {
        "nelect": nelect,
        "vbm_band_closed_shell": vbm_closed,
        "bands": bands,
    }


def verify_hvib_files(res_dir, expected_steps=None):
    """Verifies that all ``hvib_*_re`` and ``hvib_*_im`` matrices were generated.

    Args:
        res_dir (str): Path to the ``res/`` directory produced by Step 3.
        expected_steps (int or None): Optional expected number of time steps.

    Returns:
        tuple: ``(n_re, n_im)`` counts of real and imaginary vibronic Hamiltonian files.
    """
    n_re = len(glob.glob(os.path.join(res_dir, "hvib_*_re")))
    n_im = len(glob.glob(os.path.join(res_dir, "hvib_*_im")))
    if expected_steps is not None and (n_re != expected_steps or n_im != expected_steps):
        print(
            f"[WARNING] {res_dir}: found {n_re} real and {n_im} imag hvib files "
            f"(expected {expected_steps})."
        )
    return n_re, n_im


def load_vasp_matrices_for_libra(params):
    """Loads VASP-derived matrices into native Libra C++ ``CMATRIX`` lists.

    Directly prepares ``St_adi``, ``Ham_adi``, ``Hvib_adi``, ``NAC_adi``, and
    ``Basis_transform`` for consumption by ``libra_py.dynamics.tsh.compute.generic_recipe``
    and ``libra_py.workflows.nbra.decoherence_times``.

    Args:
        params (dict): Control parameters:
            * **res_dir** (`str`, critical): Path to ``<struct>/res`` directory.
            * **istep** (`int`, default: ``0``): First time step to load.
            * **fstep** (`int`, critical): Last time step (exclusive; ``nsteps = fstep - istep``).
            * **nstates** (`int` or None, default: ``None``): Optional active-space
              truncation (defaults to all states present in ``E_0.txt``).

    Returns:
        tuple: ``(NSTEPS, NSTATES, St_adi, Ham_adi, Hvib_adi, NAC_adi, Basis_transform)``
        ready to be passed into Libra's ``compute_model`` callback.
    """
    if not HAS_LIBRA:
        raise ImportError(
            "liblibra_core is required to construct CMATRIX objects. "
            "Activate libra_env and export PYTHONPATH to libra/_build/src."
        )

    critical_params = ["res_dir", "fstep"]
    default_params = {"istep": 0, "nstates": None}
    _check_input(params, default_params, critical_params)

    res_dir = params["res_dir"]
    istep = int(params["istep"])
    fstep = int(params["fstep"])
    nsteps = fstep - istep

    sample_e = np.loadtxt(os.path.join(res_dir, f"E_{istep}.txt"))
    max_nstates = len(sample_e)
    nstates = max_nstates if params["nstates"] is None else min(int(params["nstates"]), max_nstates)

    St_adi, Ham_adi, Hvib_adi, NAC_adi, Basis_transform = [], [], [], [], []

    for i in range(istep, fstep):
        # 1. Midpoint adiabatic Hamiltonian (Hartree)
        E_t0 = np.loadtxt(os.path.join(res_dir, f"E_{i}.txt"))[:nstates]
        E_t1 = np.loadtxt(os.path.join(res_dir, f"E_{i + 1}.txt"))[:nstates]
        E_mid_ha = 0.5 * (E_t0 + E_t1) * EV2HA

        ham = CMATRIX(nstates, nstates)
        for j in range(nstates):
            ham.set(j, j, complex(E_mid_ha[j], 0.0))
        Ham_adi.append(ham)

        # 2. Vibronic Hamiltonian and NACs (NAC_ab = i * Hvib_ab for a != b)
        hvib_re = np.loadtxt(os.path.join(res_dir, f"hvib_{i}_re"))[:nstates, :nstates]
        hvib_im = np.loadtxt(os.path.join(res_dir, f"hvib_{i}_im"))[:nstates, :nstates]
        hvib = CMATRIX(nstates, nstates)
        nac = CMATRIX(nstates, nstates)
        for a in range(nstates):
            for b in range(nstates):
                val = complex(hvib_re[a, b], hvib_im[a, b])
                hvib.set(a, b, val)
                if a != b:
                    nac.set(a, b, val * 1j)
                else:
                    nac.set(a, b, 0.0 + 0.0j)
        Hvib_adi.append(hvib)
        NAC_adi.append(nac)

        # 3. Time-overlap matrix S_ij
        S_re = np.loadtxt(os.path.join(res_dir, f"S_{i}_{i + 1}_re"))[:nstates, :nstates]
        S_im = np.loadtxt(os.path.join(res_dir, f"S_{i}_{i + 1}_im"))[:nstates, :nstates]
        st = CMATRIX(nstates, nstates)
        for a in range(nstates):
            for b in range(nstates):
                st.set(a, b, complex(S_re[a, b], S_im[a, b]))
        St_adi.append(st)

        # 4. Identity basis transformation
        bas = CMATRIX(nstates, nstates)
        bas.identity()
        Basis_transform.append(bas)

    return nsteps, nstates, St_adi, Ham_adi, Hvib_adi, NAC_adi, Basis_transform