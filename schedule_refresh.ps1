# Install (or remove) the Windows scheduled task that runs auto_refresh.py every 15 minutes.
#
#   powershell -ExecutionPolicy Bypass -File schedule_refresh.ps1             # install / update
#   powershell -ExecutionPolicy Bypass -File schedule_refresh.ps1 -Push       # ...and push web data after each run
#   powershell -ExecutionPolicy Bypass -File schedule_refresh.ps1 -Remove     # uninstall
#
# The task runs only while you are signed in to Windows, with no window popping up
# (pythonw.exe). If the PC was asleep or off at a run time, it catches up when it
# wakes. Most runs find nothing due and finish in a few seconds; see
# logs\auto_refresh\history.log, or run:  python auto_refresh.py --status

param(
    [switch]$Remove,
    [switch]$Push,
    [string]$Python = ""
)

$TaskName = "Fantasy Football projections auto-refresh"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Removed scheduled task '$TaskName'."
    return
}

if (-not $Python) {
    $Python = (Get-Command python -ErrorAction Stop).Source
}
$Pythonw = Join-Path (Split-Path -Parent $Python) "pythonw.exe"
if (-not (Test-Path $Pythonw)) { $Pythonw = $Python }

$Arguments = '"' + (Join-Path $ProjectDir "auto_refresh.py") + '"'
if ($Push) { $Arguments += " --push" }

$Action = New-ScheduledTaskAction -Execute $Pythonw -Argument $Arguments -WorkingDirectory $ProjectDir
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).Date -RepetitionInterval (New-TimeSpan -Minutes 15)
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 3)

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings `
    -Description "Re-runs the weekly fantasy projections (no training) before kickoffs and after each game day once nflverse and ESPN have the games. See auto_refresh.py." `
    -Force | Out-Null

Write-Host "Scheduled '$TaskName' every 15 minutes with $Pythonw"
Write-Host "Check it with:  python auto_refresh.py --status"
