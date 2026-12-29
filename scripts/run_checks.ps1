# Lance en parallèle les contrôles qui ne dépendent ni de Docker ni de Qdrant.
# Usage (depuis la racine du dépôt) : .\scripts\run_checks.ps1
$root = (Get-Location).Path
$py = Join-Path $root ".venv\Scripts\python.exe"
$tasks = [ordered]@{
    "ruff"   = "-m ruff check ."
    "pytest" = "-m pytest -q"
    "golden" = "scripts\check_golden.py"
}
$jobs = foreach ($name in $tasks.Keys) {
    Start-Job -Name $name -ScriptBlock {
        param($python, $arguments, $dir)
        Set-Location $dir
        [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
        $env:PYTHONIOENCODING = "utf-8"
        $text = & $python ($arguments -split " ") 2>&1 | Out-String
        [pscustomobject]@{ Output = $text; Code = $LASTEXITCODE }
    } -ArgumentList $py, $tasks[$name], $root
}
$jobs | Wait-Job | Out-Null
foreach ($job in $jobs) {
    $result = Receive-Job $job
    $status = if ($result.Code -eq 0) { "OK" } else { "ECHEC" }
    Write-Host "==== $($job.Name) : $status"
    ($result.Output -split "`n" | Select-Object -Last 8) -join "`n" | Write-Host
}
$jobs | Remove-Job
