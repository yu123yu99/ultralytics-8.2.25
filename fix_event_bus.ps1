$files = Get-ChildItem -Path "d:\YOLOv8\ultralytics-8.2.25\yolov8" -Filter "*.py" -Recurse
$count = 0
foreach ($f in $files) {
    $content = [System.IO.File]::ReadAllText($f.FullName)
    if ($content.Contains("yolov8.utils.event_bus")) {
        $content = $content.Replace("yolov8.utils.event_bus", "yolov8.utils.common.event_bus")
        [System.IO.File]::WriteAllText($f.FullName, $content, [System.Text.Encoding]::UTF8)
        Write-Host "Fixed: $($f.FullName)"
        $count++
    }
}
Write-Host "Total fixed: $count"
