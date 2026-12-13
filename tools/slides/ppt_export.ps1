param([string]$pptx, [string]$pdf, [string]$pngdir = "")
# Ouvre la présentation dans PowerPoint (sans fenêtre), l'exporte en PDF et, si demandé, chaque diapositive en PNG
# (contrôle visuel). Appelé par scripts/27_build_slides.py.
$ErrorActionPreference = "Stop"
$app = New-Object -ComObject PowerPoint.Application
try {
    $p = $app.Presentations.Open($pptx, -1, 0, 0)   # lecture seule, sans fenêtre
    $p.SaveAs($pdf, 32)                             # 32 = ppSaveAsPDF
    if ($pngdir) {
        New-Item -ItemType Directory -Force $pngdir | Out-Null
        $i = 1
        foreach ($s in $p.Slides) {
            $s.Export((Join-Path $pngdir ("slide-{0:D2}.png" -f $i)), "PNG", 1600, 900)
            $i++
        }
    }
    $n = $p.Slides.Count
    $p.Close()
    Write-Output "diapositives=$n"
}
finally {
    $app.Quit()
}
