# SPDX-License-Identifier: MS-PL
# Copyright (c) 2026 Don Fanning
<#
.SYNOPSIS
Compile the separate El-Modem Virtual COM Driver installer from a bundle built by build_driver.ps1.

.DESCRIPTION
Checks the bundle first: every file matches SHA256SUMS, nothing is there that SHA256SUMS does not list, and
there is no catalog, certificate or key. Then compiles el-modem-driver.iss with Inno Setup 6.

It does not run the installer: installing a driver belongs on a disposable machine
(lab/windows-installer/clean-vm/phase5-*.ps1), not on a build runner.

  build_driver_installer.ps1 -Bundle build\windows-driver -Version 0.6.0 -Out installers
#>
param([Parameter(Mandatory)][string]$Bundle, [Parameter(Mandatory)][string]$Version, [Parameter(Mandatory)][string]$Out,
      [string]$ISCC = 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe')
$ErrorActionPreference = 'Stop'
function Need($ok, $m) { if (-not $ok) { throw $m } }

$Bundle = (Resolve-Path -LiteralPath $Bundle).Path
$listed = @{}
foreach ($line in Get-Content -LiteralPath (Join-Path $Bundle 'SHA256SUMS')) {
    Need ($line -match '^([0-9a-f]{64})  (\S+)$') "malformed SHA256SUMS line: $line"
    $listed[$Matches[2]] = $Matches[1]
}
foreach ($f in Get-ChildItem -LiteralPath $Bundle -Recurse -File) {
    $rel = $f.FullName.Substring($Bundle.Length + 1).Replace('\', '/')
    if ($rel -eq 'SHA256SUMS') { continue }
    Need $listed.ContainsKey($rel) "the bundle holds $rel, which SHA256SUMS does not list"
    Need ((Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLower() -eq $listed[$rel]) "$rel does not match SHA256SUMS"
    $listed.Remove($rel)
}
Need ($listed.Count -eq 0) ("SHA256SUMS lists missing files: " + ($listed.Keys -join ', '))
# (-Include is ignored with -LiteralPath in Windows PowerShell 5.1, so filter by extension.)
Need (-not (Get-ChildItem -LiteralPath $Bundle -Recurse -File | Where-Object { $_.Extension -in '.cat', '.cer', '.pfx', '.p12', '.key', '.pem' })) 'the bundle must not contain a catalog, certificate or key'

if (-not (Test-Path -LiteralPath $ISCC)) {
    choco install innosetup -y --no-progress
    Need (Test-Path -LiteralPath $ISCC) 'Inno Setup 6 not found'
}
New-Item -ItemType Directory -Force $Out | Out-Null
& $ISCC /Q "/DBundleDir=$Bundle" "/DAppVersion=$Version" "/DOutputDir=$((Resolve-Path $Out).Path)" (Join-Path $PSScriptRoot 'el-modem-driver.iss')
Need ($LASTEXITCODE -eq 0) "ISCC failed: $LASTEXITCODE"
$setup = Join-Path $Out "el-modem-driver-$Version-windows-x86_64-setup.exe"
Need (Test-Path -LiteralPath $setup) 'ISCC produced no setup'
'{0}  {1}' -f (Get-FileHash -LiteralPath $setup -Algorithm SHA256).Hash.ToLower(), (Split-Path $setup -Leaf)
