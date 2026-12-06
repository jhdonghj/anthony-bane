param(
    [string]$SaveDir = "logs/regent_3060_d256",
    [string]$Preset = "v3_d256",
    [long]$TotalSteps = 100000000,
    [int]$NEnvs = 128,
    [int]$RolloutSteps = 128,
    [int]$MicrobatchSize = 512,
    [string]$Resume = "auto"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Missing .venv Python at $Python. Run uv venv + install torch cu126 first."
}

$env:PYTHONPATH = Join-Path $RepoRoot "python"
$env:OMP_NUM_THREADS = "4"
$env:PYTHONUNBUFFERED = "1"

Write-Host "Starting Regent A10 PPO training on RTX 3060 Laptop..."
Write-Host "  SaveDir=$SaveDir Preset=$Preset TotalSteps=$TotalSteps Microbatch=$MicrobatchSize Resume=$Resume"

& $Python python/sts2/train/ppo.py `
  --character regent `
  --preset $Preset `
  --n-envs $NEnvs --rollout-steps $RolloutSteps --no-async-rollout `
  --microbatch-size $MicrobatchSize --ppo-epochs 2 `
  --buffer-device gpu `
  --optimizer muon --muon-lr-mult 1.0 `
  --bf16 --no-compile --no-cudagraph `
  --total-steps $TotalSteps `
  --schedule-mode staged `
  --batch-stages 16384,32768 `
  --batch-milestones 0,20000000 `
  --lr-stages 2e-4,1e-4,5e-5,2.5e-5,1e-5 `
  --lr-milestones 0,20000000,45000000,70000000,90000000 `
  --lr-warmup-updates 10 `
  --ent-coef-macro 0.015 --ent-coef-combat 0.003 --ent-min-scale 0.25 `
  --aux-hp-coef 0.25 --priv-dropout 0.50 `
  --combat-practice-prob 0.50 `
  --lethal-assist-prob 0.50 --lethal-max-expansions 128 `
  --eval-every-updates 50 --eval-episodes 128 --eval-envs 32 --eval-seed 990002 `
  --save-every-updates 50 --log-every-updates 5 `
  --seed 2001 `
  --save-dir $SaveDir --resume $Resume
