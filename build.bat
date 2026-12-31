@echo off
nvcc -O3 -allow-unsupported-compiler -Xcompiler /openmp src\main.cu src\cpu_omp.cpp src\gpu_opt.cu src\gpu_bad.cu -o stencil.exe
if %ERRORLEVEL% NEQ 0 (
    echo Blad kompilacji!
    exit /b 1
)
echo Kompilacja zakonczona sukcesem: stencil.exe
