$ErrorActionPreference = "Continue"
Set-Location C:\Users\aria0\Desktop\ANIMA
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
$env:E32_MAXLEN = "1152"
$env:E32_EVAL_BATCH = "8"
$env:E32_CKPT_EVERY = "500"
$env:E32_DTYPE = "bf16"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:E32_BATCH_ROWS = "1"

$py = "C:\Users\aria0\Desktop\ANIMA\.venv\Scripts\python.exe"
$res = "experiments\results\home"

function Run-Point($name, $model) {
    $log = "run_ladder_bf16_$name.log"
    # Resume from a partial checkpoint if a previous attempt was killed.
    $part = Get-ChildItem "$res\ckpt\*_st3000_cs_d12*_part.pt" -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -like "*$name*" } | Select-Object -First 1
    if ($part) { $env:E32_RESUME = $part.FullName } else { $env:E32_RESUME = "" }
    "=== $name  resume=$env:E32_RESUME  $(Get-Date -Format 'HH:mm:ss')" |
        Tee-Object -FilePath run_ladder_bf16_status.log -Append
    & $py @("-X","utf8","-u","experiments\e32_gen.py","--model",$model,
            "--steps","3000","--p2","--comp-surface","--n-demo","12",
            "--eval-entities","both","--kinds","direct,p2") 2>&1 |
        Out-File $log -Encoding utf8
    "=== $name EXIT=$LASTEXITCODE  $(Get-Date -Format 'HH:mm:ss')" |
        Tee-Object -FilePath run_ladder_bf16_status.log -Append
}

Run-Point "135M" "HuggingFaceTB/SmolLM2-135M"
Run-Point "360M" "HuggingFaceTB/SmolLM2-360M"
Run-Point "17B"  "HuggingFaceTB/SmolLM2-1.7B"

"LADDER BF16 DONE $(Get-Date -Format 'HH:mm:ss')" | Out-File run_ladder_bf16.flag -Encoding utf8
