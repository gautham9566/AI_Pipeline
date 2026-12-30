$env:TINYASR_M3_MODEL = 'C:\Users\gapuppala\Documents\Codex\2026-12-29\hi\TinyASR-Training\m3\models\M3C-epoch-03-b08f5b76b470.tzf'
$env:TINYASR_M3_RUNTIME = 'C:\Users\gapuppala\Documents\Codex\2026-12-29\hi\TinyASR-Training\runtime\m3\tinyasr_m3.dll'
$env:TINYASR_V3_HOME = 'C:\Users\gapuppala\Documents\Codex\2026-12-29\i-want-to-make-this-model\ensemble-v3-quantized'
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\app.py"
