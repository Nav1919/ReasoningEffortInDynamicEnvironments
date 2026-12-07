param(
    [Parameter(Mandatory=$true)][string]$Container,
    [Parameter(Mandatory=$true)][ValidateRange(1,1200)][int]$Seconds,
    [Parameter(Mandatory=$true)][string]$Receipt,
    [switch]$TestOnly
)
$ErrorActionPreference='Stop'
if ($Container -notmatch '^hermes-local-experiment-dev-[a-z0-9-]{1,48}$') { throw 'Unexpected experiment container' }
$receiptTarget=[IO.Path]::GetFullPath($Receipt)
$allowedRoot=[IO.Path]::GetFullPath($PSScriptRoot)+[IO.Path]::DirectorySeparatorChar
if (-not $receiptTarget.StartsWith($allowedRoot,[StringComparison]::OrdinalIgnoreCase)) { throw 'Unexpected watchdog receipt directory' }
$clock=[Diagnostics.Stopwatch]::StartNew()
$observed=$false
while ($clock.Elapsed.TotalSeconds -lt $Seconds) {
    $state=& docker inspect --format '{{.State.Running}}' $Container 2>$null
    if ($LASTEXITCODE -eq 0) {
        $observed=$true
        if ($state -eq 'false') { exit 0 }
    }
    Start-Sleep -Milliseconds 500
}
$state=& docker inspect --format '{{.State.Running}}' $Container 2>$null
if ($LASTEXITCODE -eq 0 -and $state -eq 'true') {
    & docker kill $Container | Out-Null
    if (-not $TestOnly) { & docker stop --time 5 hermes-local-experiment-model | Out-Null }
    $record=@{container=$Container;state='deadline-stopped';elapsed_seconds=$clock.Elapsed.TotalSeconds;
        finished_utc=[DateTime]::UtcNow.ToString('o');automatic_retry=$false}
    $record | ConvertTo-Json | Set-Content -LiteralPath $receiptTarget -Encoding UTF8
    exit 1
}
if (-not $observed) { exit 2 }
