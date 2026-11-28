# Durable chain: wait for generate_optima PID, then train PackoFlow-S, eval, discovery.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot\..
$Root = (Get-Location).Path
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir, (Join-Path $Root "checkpoints"), (Join-Path $Root "artifacts") | Out-Null

function Stamp($msg) {
  $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
  "$ts $msg" | Tee-Object -FilePath (Join-Path $LogDir "chain.out") -Append
}

$genPidPath = Join-Path $LogDir "generate_optima.pid"
if (Test-Path $genPidPath) {
  $genPid = [int](Get-Content $genPidPath | Select-Object -First 1)
  Stamp "waiting for generate_optima PID=$genPid"
  try {
    Wait-Process -Id $genPid -ErrorAction Stop
    Stamp "generate_optima exited"
  } catch {
    Stamp "generate_optima already gone or wait failed: $_"
  }
} else {
  Stamp "no generate_optima.pid — continuing"
}

# Summarize dataset
& python -c @"
import json, h5py
from pathlib import Path
p=Path('data/optima_synthetic.h5')
meta={}
if p.exists():
  with h5py.File(p,'r') as f:
    ns=[int(f[k].attrs['n']) for k in f.keys()]
    qs=[float(f[k].attrs['q']) for k in f.keys()]
    meta={'records':len(ns),'n_min':min(ns),'n_max':max(ns),'unique_n':len(set(ns)),'q_mean':sum(qs)/len(qs)}
Path('logs/optima_summary.json').write_text(json.dumps(meta,indent=2))
print(meta)
"@ 2>&1 | Tee-Object -FilePath (Join-Path $LogDir "chain.out") -Append

Stamp "starting PackoFlow-S train 3000 steps"
$env:PYTHONUNBUFFERED = "1"
$trainArgs = @(
  "-u","scripts/train.py",
  "--profile","small",
  "--config","configs/model_small.yaml",
  "--n-min","50","--n-max","200",
  "--steps","3000",
  "--batch","32",
  "--device","cuda",
  "--bf16",
  "--optima","data/optima_synthetic.h5",
  "--out","checkpoints/packoflow_s.pt",
  "--metrics-out","checkpoints/packoflow_s.metrics.json",
  "--log-every","20",
  "--val-every","100",
  "--ckpt-every","500"
)
& python @trainArgs 2>&1 | Tee-Object -FilePath (Join-Path $LogDir "train_s.out") -Append
$trainExit = $LASTEXITCODE
Stamp "train exit=$trainExit"

$ckpt = Join-Path $Root "checkpoints\packoflow_s_ema.pt"
if (-not (Test-Path $ckpt)) { $ckpt = Join-Path $Root "checkpoints\packoflow_s.pt" }

Stamp "eval Mode A vs Packomania using $ckpt"
& python scripts/eval_vs_packomania.py --ckpt $ckpt --profile small --device cuda --mode scratch --batch 4 --out artifacts/eval_mode_a.json --n-list "50,75,100,125,150,175,200" 2>&1 | Tee-Object -FilePath (Join-Path $LogDir "eval_mode_a.out") -Append

Stamp "eval Mode B partial"
& python scripts/eval_vs_packomania.py --ckpt $ckpt --profile small --device cuda --mode partial --batch 4 --out artifacts/eval_mode_b.json --n-list "50,100,150,200" 2>&1 | Tee-Object -FilePath (Join-Path $LogDir "eval_mode_b.out") -Append

Stamp "discovery campaign_s"
& python scripts/run_discovery.py --preset campaign_s --ckpt $ckpt --device cuda --export-dir artifacts/discovery_s --iterations 40 2>&1 | Tee-Object -FilePath (Join-Path $LogDir "discovery_s.out") -Append
Stamp "chain complete"
