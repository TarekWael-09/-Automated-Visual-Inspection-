param(
    [Parameter(Mandatory=$true)][string]$DatasetRoot,
    [string]$OutputDir = "results/experiment",
    [ValidateSet("cpu", "cuda", "auto")][string]$Device = "cpu",
    [int]$BatchSize = 2,
    [switch]$RunRobustness
)

$ErrorActionPreference = "Stop"

Write-Host "Auditing the MVTec AD pill/capsule dataset..."
python -m src.audit --data-root $DatasetRoot --output results/dataset_audit.json
if ($LASTEXITCODE -ne 0) { throw "Dataset audit failed." }

foreach ($seed in @(42, 52, 62)) {
    Write-Host "Running seed $seed on $Device..."
    $argsList = @(
        "-m", "src.experiment",
        "--data-root", $DatasetRoot,
        "--output-dir", $OutputDir,
        "--seed", "$seed",
        "--batch-size", "$BatchSize",
        "--device", $Device
    )
    if ($RunRobustness) { $argsList += "--robustness" }
    python @argsList
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed for seed $seed." }
}

python -m src.analyze_results `
    --inputs "$OutputDir/metrics/seed_results_42.csv" `
             "$OutputDir/metrics/seed_results_52.csv" `
             "$OutputDir/metrics/seed_results_62.csv" `
    --scores-root "$OutputDir/scores" `
    --output-dir results/analysis
if ($LASTEXITCODE -ne 0) { throw "Statistical aggregation failed." }

python -m src.plots --csv results/analysis/summary_by_category_and_macro.csv
if ($LASTEXITCODE -ne 0) { throw "Plot generation failed." }
Write-Host "Completed. Review results/ and the run metadata before reporting any values."
