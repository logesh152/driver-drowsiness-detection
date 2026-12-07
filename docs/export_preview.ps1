$ErrorActionPreference = "Stop"
$src = "C:\Users\loges\Documents\Qoder\2026-12-06\fcf8c1f4\driver_drowsiness_detection\docs\Driver_Drowsiness_Detection_Report.docx"
$dst = "C:\Users\loges\Documents\Qoder\2026-12-06\fcf8c1f4\driver_drowsiness_detection\docs\report_preview.pdf"

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open($src, $false, $true)
foreach ($field in $doc.Fields) { $field.Update() | Out-Null }
if ($doc.TablesOfContents.Count -gt 0) { $doc.TablesOfContents.Item(1).Update() }
$pages = $doc.ComputeStatistics(2)
$doc.SaveAs2($dst, 17)
$doc.Close($false)
$word.Quit()
Write-Output ("PDF exported, pages=" + $pages)
