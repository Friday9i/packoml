$ErrorActionPreference = "Continue"
Set-Location c:\Users\karld\packoml
$env:PYTHONUNBUFFERED = "1"
$trainPid = [int](Get-Content logs/train_all128.pid | Select-Object -First 1)
"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') waiting train_all128 PID=$trainPid" | Tee-Object logs/post_train_all128.out -Append
try { Wait-Process -Id $trainPid -ErrorAction Stop } catch {}
"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') train_all128 done" | Tee-Object logs/post_train_all128.out -Append

$ckpt = "checkpoints/packoflow_s_all128_ema.pt"
if (-not (Test-Path $ckpt)) { $ckpt = "checkpoints/packoflow_s_all128.pt" }
Copy-Item $ckpt "checkpoints/packoflow_s.pt" -Force -ErrorAction SilentlyContinue
if (Test-Path "checkpoints/packoflow_s_all128_ema.pt") {
  Copy-Item "checkpoints/packoflow_s_all128_ema.pt" "checkpoints/packoflow_s_ema.pt" -Force
}

python -u scripts/eval_vs_packomania.py --ckpt $ckpt --profile small --device cuda --mode scratch --batch 4 --out artifacts/eval_mode_a_all128.json --n-list "50,75,100,125,150,175,200" 2>&1 | Tee-Object logs/eval_mode_a_all128.out -Append
python -u scripts/eval_vs_packomania.py --ckpt $ckpt --profile small --device cuda --mode partial --batch 4 --out artifacts/eval_mode_b_all128.json --n-list "50,100,150,200" 2>&1 | Tee-Object logs/eval_mode_b_all128.out -Append
"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') eval128 complete" | Tee-Object logs/post_train_all128.out -Append
