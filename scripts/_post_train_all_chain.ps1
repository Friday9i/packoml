$ErrorActionPreference = "Continue"
Set-Location c:\Users\karld\packoml
$env:PYTHONUNBUFFERED = "1"
$trainPid = [int](Get-Content logs/train_all.pid | Select-Object -First 1)
"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') waiting train_all PID=$trainPid" | Tee-Object logs/post_train_all.out -Append
try { Wait-Process -Id $trainPid -ErrorAction Stop } catch {}
"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') train_all done" | Tee-Object logs/post_train_all.out -Append

$ckpt = "checkpoints/packoflow_s_all_ema.pt"
if (-not (Test-Path $ckpt)) { $ckpt = "checkpoints/packoflow_s_all.pt" }
# Also refresh main S ckpt alias for discovery defaults
Copy-Item $ckpt "checkpoints/packoflow_s.pt" -Force
if (Test-Path "checkpoints/packoflow_s_all_ema.pt") {
  Copy-Item "checkpoints/packoflow_s_all_ema.pt" "checkpoints/packoflow_s_ema.pt" -Force
}

python -u scripts/eval_vs_packomania.py --ckpt $ckpt --profile small --device cuda --mode scratch --batch 4 --out artifacts/eval_mode_a_all.json --n-list "50,75,100,125,150,175,200" 2>&1 | Tee-Object logs/eval_mode_a_all.out -Append
python -u scripts/eval_vs_packomania.py --ckpt $ckpt --profile small --device cuda --mode partial --batch 4 --out artifacts/eval_mode_b_all.json --n-list "50,100,150,200" 2>&1 | Tee-Object logs/eval_mode_b_all.out -Append
"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') eval complete" | Tee-Object logs/post_train_all.out -Append
