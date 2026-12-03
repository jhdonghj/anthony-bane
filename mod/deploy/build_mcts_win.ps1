$ErrorActionPreference = 'Stop'
$deployDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$modRoot = Split-Path -Parent $deployDir
$nativeRoot = Join-Path $modRoot "native"
$buildDir = Join-Path $nativeRoot "build"
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

# Auto-locate modern 64-bit WinLibs g++ (or fallback to PATH g++)
$gpp = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter "g++.exe" -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty FullName
if (-not $gpp) {
    $gpp = (Get-Command g++ -ErrorAction Stop).Source
}
Write-Host "Using g++: $gpp"
& $gpp --version | Select-Object -First 1

$src = Join-Path $nativeRoot "src\mcts_c_api.cpp"
$out = Join-Path $buildDir "sts2_mcts.dll"

# Static-linked C++20 AVX2/FMA build (zero external DLL dependencies, exact training capacities)
& $gpp -O3 -mavx2 -mfma -std=c++20 -shared -DSTS2_BUILDING_DLL `
    -DSTS2_E2E_V2=1 -DSTS2_MAX_PILE=160 -DSTS2_MAX_MASTER_DECK=128 -DSTS2_MAX_CHOICE_CANDS=48 -DSTS2_MAX_DECK_GROUPS=60 `
    -I (Join-Path $nativeRoot "src") `
    $src -o $out `
    -static -static-libgcc -static-libstdc++ `
    -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic

if ($LASTEXITCODE -ne 0) {
    throw "g++ compilation failed with exit code $LASTEXITCODE"
}

Write-Host "Built successfully: $out"
Get-Item $out | Select-Object Name, Length, LastWriteTime
