param(
    [string]$ProjectRoot = $PSScriptRoot
)

$resolvedRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
$sourceRoot = Join-Path $resolvedRoot "yolov8"
if (-not (Test-Path -LiteralPath $sourceRoot -PathType Container)) {
    throw "YOLOv8 source directory does not exist: $sourceRoot"
}

$files = Get-ChildItem -LiteralPath $sourceRoot -Filter "*.py" -Recurse -File
$count = 0
foreach ($f in $files) {
    $content = [System.IO.File]::ReadAllText($f.FullName)
    if ($content.Contains("yolov8.utils.event_bus")) {
        $content = $content.Replace("yolov8.utils.event_bus", "yolov8.utils.common.event_bus")
        $utf8 = [System.Text.UTF8Encoding]::new($false)
        [System.IO.File]::WriteAllText($f.FullName, $content, $utf8)
        Write-Host "Fixed: $($f.FullName)"
        $count++
    }
}
Write-Host "Total fixed: $count"
