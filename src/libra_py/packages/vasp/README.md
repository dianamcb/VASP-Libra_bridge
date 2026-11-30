# VASP–Libra Interface (`libra_py.packages.vasp`)

A modular, system-agnostic Python interface bridging the **Vienna Ab initio Simulation Package (VASP)** with the **Libra** quantum dynamics library for Non-Adiabatic Molecular Dynamics (NBRA-TSH) simulations in periodic systems.

This module implements all **pre-FSSH** workflow stages in a structure-independent manner:
1. **AIMD Snapshot Extraction:** Extracts equilibrated geometries from VASP `XDATCAR` trajectories.
2. **Single-Point Preparation & Distribution:** Generates $\Gamma$-point `KPOINTS`, static `INCAR` files (`NSW = 0`, `ISYM = 0`, `LWAVE = .TRUE.`), and throttled SLURM Job Array scripts, plus `WAVECAR` verification.
3. **Condensed Overlap, NAC & Vibronic Hamiltonian Construction (Steps 2 + 3):** Parses adjacent `WAVECAR` pairs in memory via `pyvaspwfc` to compute time-overlap matrices $S_{ij}(t, t+\Delta t)$, Hammes-Schiffer–Tully (HST) non-adiabatic couplings $d_{ij}$, and adiabatic vibronic Hamiltonians $H^{\text{vib}}_{ij}$ without writing intermediate plane-wave data to disk.
4. **Pre-FSSH Indexing & Libra `CMATRIX` Loader:** Extracts `NELECT` and band occupations from `OUTCAR` to map Kohn–Sham bands to Libra's 0-based `ISTATE` index, verifies `hvib` files, and loads matrices directly into Libra C++ `CMATRIX` objects for `tsh_dynamics.generic_recipe`.

---

## Prerequisites

- **Python 3.9+** with `numpy`, `scipy`, `h5py`, and `ase`
- **VASP** (for AIMD and single-point `WAVECAR` generation)
- **[pyvaspwfc](https://github.com/QijingZheng/pyvaspwfc)** (for reading binary VASP `WAVECAR` files)
- **[Libra](https://github.com/Quantum-Dynamics-Hub/libra-code)** (`devel` branch, required for Step 4 `CMATRIX` loading and TSH dynamics)

```bash
# Clone pyvaspwfc if not already installed
git clone https://github.com/QijingZheng/pyvaspwfc.git pyvaspwfc_source
```

---

## Expected Directory Layout

All functions automatically discover structure folders without hardcoding material names (e.g., `TiO2` or any other periodic system):

```text
project_root/
├── AIMD/
│   └── TiO2/                  # Any structure name
│       ├── XDATCAR            # Thermalized VASP AIMD trajectory
│       └── POTCAR             # VASP pseudopotential
└── NAMD/                      # Run the workflow scripts from here
    ├── methods.py             # Or import from libra_py.packages.vasp.methods
    └── TiO2/                  # Created automatically
        ├── snap_000/ ... snap_999/
        └── res/               # E_*.txt, S_*_re/im, hvib_*_re/im (or .npz)
```

---

## Step-by-Step Example Workflow

Below is a complete example showing how to call each pre-FSSH stage from `methods.py` (for instance, on a `TiO2` benchmark trajectory).

### Step 1: Extract Equilibrated Snapshots from `XDATCAR`

```python
import methods as vasp_methods

# Discover all structures inside ../AIMD/ that contain an XDATCAR
structures = vasp_methods.discover_structures("../AIMD", required_file="XDATCAR")

for struct in structures:
    n_snaps = vasp_methods.extract_xdatcar_snapshots({
        "xdatcar_file": f"../AIMD/{struct}/XDATCAR",
        "output_dir": struct,
        "n_snapshots": 1000,   # Last 1000 equilibrated frames (e.g. 1 ps at dt=1.0 fs)
    })
    print(f"{struct}: extracted {n_snaps} POSCAR snapshots.")
```

### Step 2: Generate Single-Point Inputs & SLURM Job Array

```python
import methods as vasp_methods

vasp_methods.generate_kpoints_gamma("KPOINTS_SP")

for struct in vasp_methods.discover_structures(".", required_file="snap_000"):
    incar_file = vasp_methods.vasp_input_static({
        "output_path": f"INCAR_{struct}",
        "encut": 500,
        "ediff": "1E-06",
        "ncore": 8,
        "extra_tags": {
            "IVDW": 11,
            # Add system-specific tags (e.g., LDAU, MAGMOM) here if needed
        },
    })

    script_file = vasp_methods.vasp_distribute_slurm({
        "struct_dir": struct,
        "potcar_path": f"../AIMD/{struct}/POTCAR",
        "incar_path": incar_file,
        "kpoints_path": "KPOINTS_SP",
        "vasp_exe": "/path/to/vasp_std",
        "output_script": f"submit_sp_{struct}.sh",
        "job_name": f"SP_{struct}",
        "istep": 0,
        "fstep": 999,
        "max_concurrent": 20,
        "ntasks_per_node": 32,
        "partition": "general",
    })
    print(f"Generated {script_file}. Submit with: sbatch {script_file}")
```

After the SLURM Job Array finishes, verify that all `WAVECAR` files are present and non-empty:

```python
valid, missing = vasp_methods.verify_wavecars("TiO2", expected_count=1000)
print(f"Valid WAVECARs: {valid}, Missing: {missing}")
```

### Step 3: Condensed Overlap ($S_{ij}$), NAC ($d_{ij}$), and Vibronic Hamiltonian ($H^{\text{vib}}$)

Evaluates the time-overlaps and HST couplings in atomic units ($\hbar = 1$):

$$S_{ij}(t, t+\Delta t) = \langle \Psi_i(t) | \Psi_j(t+\Delta t) \rangle, \qquad d_{ij}\!\left(t+\frac{\Delta t}{2}\right) = \frac{S_{ij} - S_{ji}^*}{2\Delta t}$$

$$H^{\text{vib}}_{ij}\!\left(t+\frac{\Delta t}{2}\right) = \delta_{ij}\frac{E_i(t) + E_i(t+\Delta t)}{2} - i\,d_{ij}\!\left(t+\frac{\Delta t}{2}\right)$$

```python
import methods as vasp_methods

summary = vasp_methods.run_vasp_nbra_step2_3({
    "struct_dir": "TiO2",
    "bmin": 1,               # 1-based lower KS band index of active window
    "bmax": 50,              # 1-based upper KS band index (inclusive)
    "dt": 1.0,               # AIMD POTIM in fs
    "ispin": 1,              # 1 = alpha (or closed-shell), 2 = beta
    "ikpt": 1,               # Gamma point
    "pyvaspwfc_path": "./pyvaspwfc_source",
    "save_ascii": True,      # Writes E_*.txt, S_*_re/im, hvib_*_re/im
    "save_npz": True,        # Also writes Libra-compatible sparse .npz matrices
})
print(summary)
```

### Pre-Step 4: Active-Space Band Indexing & Loading into Libra `CMATRIX`

Inspect `OUTCAR` to determine the exact 0-based `ISTATE` index for FSSH, verify all `hvib` files, and load the matrices directly into Libra:

```python
import methods as vasp_methods

# 1. Verify Step 3 output
n_re, n_im = vasp_methods.verify_hvib_files("TiO2/res", expected_steps=999)

# 2. Inspect NELECT and band occupations to choose ISTATE
info = vasp_methods.read_vasp_outcar_info("TiO2/snap_000/OUTCAR", bmin=1, bmax=50)
print("NELECT:", info["nelect"], "| Closed-shell VBM band:", info["vbm_band_closed_shell"])
for b in info["bands"]:
    print(f"Band {b['band']:4d} (Libra idx {b['libra_index']:3d}): "
          f"E = {b['energy_ev']:8.4f} eV, occ = {b['occupation']:.4f}")

# 3. Load matrices as native Libra C++ CMATRIX lists (requires libra_env)
NSTEPS, NSTATES, St_adi, Ham_adi, Hvib_adi, NAC_adi, Basis_transform = (
    vasp_methods.load_vasp_matrices_for_libra({
        "res_dir": "TiO2/res",
        "istep": 0,
        "fstep": 999,
    })
)
# Pass St_adi, Ham_adi, Hvib_adi, NAC_adi, Basis_transform directly into
# compute_model() and libra_py.dynamics.tsh.compute.generic_recipe(...)
```

---

## License

Distributed under the GNU General Public License v3.0 (GPLv3), consistent with the [Libra](https://github.com/Quantum-Dynamics-Hub/libra-code) project.