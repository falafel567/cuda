$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path "results" | Out-Null
$OUT = "results/results.csv"
"variant,N,R,BS,outN,time_s,gflops,cgma,verify" | Out-File -FilePath $OUT -Encoding utf8

Write-Host "=== 1. Stabilizacja N_stab (BS=32, R=4 oraz R=36) ==="
foreach ($R in @(4, 36)) {
    foreach ($N in @(512, 1024, 1536, 2048, 3072, 4096)) {
        .\stencil.exe $N $R 32 5 0 opt 1 | Out-File -FilePath $OUT -Append -Encoding utf8
    }
}

Write-Host "=== 2. Porownanie CPU vs GPU_OPT vs GPU_BAD (BS=16 i BS=32, N=2048, R=4 i R=24) ==="
foreach ($R in @(4, 24)) {
    foreach ($BS in @(16, 32)) {
        .\stencil.exe 2048 $R $BS 5 1 all 1 | Out-File -FilePath $OUT -Append -Encoding utf8
    }
}

Write-Host "Gotowe! Wyniki zapisano do $OUT"
