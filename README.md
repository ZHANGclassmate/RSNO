# Ring-Spectral Neural Operators (RSNO)

Code and experimental scripts for:

> **Ring-spectral neural operators for forecasting encrypted dynamics**  
> Chen Zhang, Lu Zheng*, Huakun Huang*, and Chunhua Su

## Requirements

- Linux (`x86_64`), GCC >= 11 (OpenMP), CMake >= 3.16, Ninja
- OpenFHE v1.4.2
- Python >= 3.10 (`numpy`, `scipy`, `matplotlib`, `torch`)

Container definitions are provided in `Dockerfile` and `Dockerfile.train`.

## Data, Checkpoints, and Benchmark Logs

Trained weights, synthetic PDE datasets, and OpenFHE benchmark logs are packaged in [Release `v1.0` (`rsno-data-and-logs.zip`)](https://github.com/ZHANGclassmate/RSNO/releases/tag/v1.0). Extract the archive into the repository root before reproducing tables, figures, or encrypted rollouts.

## Reproducing Numerical Verification, Tables, and Figures

1. **Theorem 1 algebraic identities** (runs directly after cloning):
   ```bash
   python3 python/verify_theorem1.py
   ```
2. **Table 1, Extended Data Tables 3 and 6, and quantitative figures** (after extracting `rsno-data-and-logs.zip`):
   ```bash
   python3 python/reproduce_tables.py
   for s in scripts/figures/plot_*.py; do python3 "$s"; done
   ```
   Figures are written to `figures/` (programmatic schematic panels to `figures/components/`).

## Building OpenFHE v1.4.2 and C++ Evaluators

```bash
mkdir -p third_party opt
git clone --depth 1 --branch v1.4.2   https://github.com/openfheorg/openfhe-development.git third_party/openfhe-development

cd third_party/openfhe-development
git apply ../../patches/openfhe_v1.4.2_rsno.patch
cmake -S . -B build -G Ninja   -DCMAKE_BUILD_TYPE=Release   -DCMAKE_INSTALL_PREFIX="$(pwd)/../../opt/openfhe-v1.4.2"   -DWITH_OPENMP=ON -DWITH_NATIVEOPT=ON   -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF
cmake --build build -j"$(nproc)"
cmake --install build
cd ../..

OPENFHE_PREFIX="$(pwd)/opt/openfhe-v1.4.2"
for target in gate0 gate1 gate2; do
  cmake -S "$target" -B "build/$target" -G Ninja     -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$OPENFHE_PREFIX"
  cmake --build "build/$target" -j"$(nproc)"
done
```

## Running Encrypted Benchmarks

```bash
export LD_LIBRARY_PATH="$(pwd)/opt/openfhe-v1.4.2/lib:${LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=16

# Two-layer numerical check (Extended Data Table 1)
./build/gate0/rsno_gate0_probe

# 1D Kuramoto-Sivashinsky (128-bit classical uniform ternary)
./build/gate1/rsno_gate1_eval   --mode rsno --path 2 --weights gate1/weights/rsno_ks_s256_all16.json   --keydist UNIFORM_TERNARY --scaling FLEXIBLEAUTO   --scale 50 --first 51 --rem 6 --digits 4   --traj 0 --steps 80 --out /tmp/rsno_1d_t0.json

# 2D Aliev-Panfilov cardiac sheet (128-bit classical uniform ternary)
./build/gate2/rsno_gate2_eval   --mode rsno2d --weights gate2/weights/rsno_2d_cardiac_v2_64x64.json   --keydist UNIFORM_TERNARY --scale 49 --first 58 --rem 7 --digits 4   --traj 0 --steps 10 --out /tmp/rsno_2d_t0.json
```

Pass `--scale 46 --first 50 --digits 4` for the 1D post-quantum configuration, `--keydist SPARSE_ENCAPSULATED --scale 58 --first 59` for OpenFHE default sparse encapsulation, or `--mode rsno_3l --weights gate1/weights/rsno_ks_3layer_s256.json` for the three-layer 1D model.

## Training from Scratch

```bash
# 1D Kuramoto-Sivashinsky
python3 gate1/generate_ks_data.py
python3 gate1/train_rsno_ks.py
python3 gate1/train_rsno_ks_3layer.py
python3 gate1/benchmark_fair_baselines_v3.py

# 2D Aliev-Panfilov cardiac sheets
python3 gate2/cardiac_2d_solver.py
python3 gate2/train_rsno_2d_cardiac_v2.py
python3 gate2/train_cardiac_v3_baselines_and_scar.py
python3 gate2/ablate_cardiac_hoo_ry_v53.py
python3 gate2/eval_20step_long_horizon_v41.py
```

## License

MIT License. See [LICENSE](LICENSE).
