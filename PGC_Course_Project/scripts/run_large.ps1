# scripts/run_large.ps1
# 10M to 40M row benchmarks. Run from the PGC_Course_Project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_large.ps1                     (every prepared dataset)
#   powershell -ExecutionPolicy Bypass -File scripts\run_large.ps1 -Datasets synthetic
# Close other apps first: a 5.12 GB table must fit in free RAM and in GPU memory.
param([string[]]$Datasets = @("synthetic", "text", "criteo"))
$exe = ".\embedding_bag.exe"
$failed = 0

$sizes = @(
    @{tag="10M_d32";  V=10000000; D=32},
    @{tag="20M_d32";  V=20000000; D=32},
    @{tag="40M_d32";  V=40000000; D=32},
    @{tag="10M_d64";  V=10000000; D=64},
    @{tag="10M_d128"; V=10000000; D=128}
)

foreach ($d in $Datasets) {
    $bag = "data\$d.bag"
    if ($d -ne "synthetic" -and -not (Test-Path $bag)) {
        Write-Host "SKIPPED $d : $bag not found (run scripts\prepare_$d.py)"
        continue
    }
    $csv = "results/large_$d.csv"
    Remove-Item $csv -ErrorAction SilentlyContinue
    foreach ($s in $sizes) {
        $needGB = [math]::Round($s.V * $s.D * 4 / 1e9, 2)
        foreach ($mode in @("sum", "mean")) {
            $freeGB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1024 / 1e9, 2)
            if ($freeGB -lt $needGB + 0.3) {
                Write-Host "WARNING: table needs $needGB GB, only $freeGB GB RAM free. CPU time may be wrong."
            }
            $a = @("--tag", $s.tag, "--V", $s.V, "--D", $s.D, "--B", 20000, "--avg", 32,
                   "--mode", $mode, "--reps", 20, "--dataset", $d, "--csv", $csv)
            if ($d -ne "synthetic") { $a += @("--data", $bag) }
            & $exe @a
            if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $d $($s.tag) $mode"; $failed++ }
        }
    }
}
Write-Host "Finished with $failed failure(s). Now run: python scripts\plot_large.py"
exit $failed
