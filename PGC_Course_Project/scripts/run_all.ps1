# scripts/run_all.ps1
# Run from the PGC_Course_Project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$exe = ".\embedding_bag.exe"
New-Item -ItemType Directory -Force -Path results | Out-Null
Remove-Item results\results.csv -ErrorAction SilentlyContinue

$sizes = @(
    @{tag="small";  V=10000;   D=64},
    @{tag="medium"; V=100000;  D=128},
    @{tag="large";  V=500000;  D=128},
    @{tag="xlarge"; V=1000000; D=256}
)

foreach ($s in $sizes) {
    foreach ($pat in @("random", "local")) {
        foreach ($len in @("uniform", "variable")) {
            foreach ($mode in @("sum", "mean")) {
                & $exe --tag $($s.tag) --V $($s.V) --D $($s.D) --B 20000 --avg 32 `
                       --pattern $pat --lens $len --mode $mode --reps 20
                if ($LASTEXITCODE -ne 0) {
                    Write-Host "FAILED: $($s.tag) $pat $len $mode" -ForegroundColor Red
                }
            }
        }
    }
}
Write-Host "All runs finished. Now run: python scripts\plot_results.py" -ForegroundColor Green