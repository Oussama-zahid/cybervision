param([string]$docx, [string]$pdf)
# Ouvre le .docx dans Word, met à jour les champs (numéros SEQ, table des matières, listes des figures et des
# tableaux), enregistre puis exporte en PDF (signets sur les titres). Appelé par scripts/25_build_docs.py.
$ErrorActionPreference = "Stop"
$w = New-Object -ComObject Word.Application
$w.DisplayAlerts = 0
$w.Visible = $false
try {
    $d = $w.Documents.Open($docx, $false, $false, $false)
    $d.Fields.Update() | Out-Null
    # Numéro de légende (champ SEQ, type 12) : même police que l'étiquette qui ouvre la légende (« Figure », « Fig. »,
    # « TABLE »), sinon Word lui donne la police par défaut du paragraphe. \* MERGEFORMAT la conserve aux mises à jour.
    foreach ($f in $d.Fields) {
        if ($f.Type -eq 12) {
            $lab = $f.Result.Paragraphs(1).Range.Characters(1).Font
            $f.Result.Font.Bold = $lab.Bold
            $f.Result.Font.Size = $lab.Size
        }
    }
    foreach ($t in $d.TablesOfContents) { $t.Update() | Out-Null }
    $d.Repaginate()
    foreach ($t in $d.TablesOfContents) { $t.UpdatePageNumbers() | Out-Null }
    $pages = $d.ComputeStatistics(2)
    $d.Save()
    $d.ExportAsFixedFormat($pdf, 17, $false, 0, 0, 0, 0, 0, $true, $true, 1)
    $d.Close(0)
    Write-Output "pages=$pages"
}
finally {
    $w.Quit()
}
