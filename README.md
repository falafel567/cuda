# Projekt CUDA – Stencil 2D (PKG 2026/2027)

**Autorzy:**
- Błażej Kuliszak (nr indeksu: **166435**)
- Jakub Okupniczak (nr indeksu: **166463**)

## Struktura projektu (podział na osobne pliki źródłowe)
- `src/common.h` – wspólne deklaracje, makro `CUDA_CHECK`, funkcje pomocnicze (`fill_input`, `verify_results`, `median`).
- `src/cpu_omp.cpp` – równoległy kod referencyjny CPU (OpenMP).
- `src/gpu_opt.cu` – wariant 1 GPU: *coalesced* w pamięci globalnej + brak konfliktów banków w pamięci współdzielonej.
- `src/gpu_bad.cu` – wariant 2 GPU: *uncoalesced* w pamięci globalnej + *32-way bank conflict* w pamięci współdzielonej (poprawna transpozycja, weryfikacja `OK`).
- `src/main.cu` – sterownik eksperymentów, alokacja pamięci, wyliczanie `grid`/`block`, pomiar czasu `cudaEvent`, `GFLOP/s` i `CGMA`.
- `Makefile` / `build.bat` – skrypty kompilacji dla Linux / Windows.
- `scripts/run_experiments.ps1` / `scripts/run_experiments.sh` – uruchamianie serii pomiarowych.
- `scripts/analyze.py` – analiza `results/results.csv` i obliczanie szacunkowej energii (`P_nom * t`).
- `figures/` – wykresy dostępu do **pamięci globalnej** (`global_memory_access.png`) oraz **banków pamięci współdzielonej** (`shared_*.png`).
- `results/results.csv` – rzeczywiste wyniki pomiarów z komputera testowego (Intel Core i5-8300H + NVIDIA GeForce GTX 1050 Mobile).

## Instrukcja kompilacji i uruchamiania

### Linux (GCC + CUDA Toolkit)
```bash
make
chmod +x scripts/run_experiments.sh
./scripts/run_experiments.sh
python3 scripts/analyze.py results/results.csv 45 50
```

### Windows (PowerShell + Visual Studio + CUDA Toolkit)
```powershell
# Załadowanie środowiska VS 2026 z kompatybilnym MSVC 14.38 i kompilacja:
cmd /c '"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.38 && build.bat'

# Uruchomienie serii eksperymentów:
powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1

# Analiza wyników i szacunkowej energii (i5-8300H = 45 W, GTX 1050 Mobile = 50 W):
python scripts\analyze.py results\results.csv 45 50
```

### Pojedyncze uruchomienie
```text
stencil.exe N R BS [reps=5] [verify=1] [mode=all|opt|bad|cpu] [csv=0|1]
```
Przykład:
```powershell
.\stencil.exe 2048 24 32 5 1 all 0
```
