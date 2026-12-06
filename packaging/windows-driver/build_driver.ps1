# SPDX-License-Identifier: MS-PL
# Copyright (c) 2026 Don Fanning
<#
.SYNOPSIS
Build the El-Modem virtual COM driver bundle from source with a pinned WDK, unsigned.

.DESCRIPTION
1. Reconstructs the driver source (prepare_source.py: pinned Microsoft files + overlay, hash-checked).
2. Restores the pinned WDK/SDK NuGet packages (nuget\packages.config) with a hash-pinned nuget.exe.
3. Builds the UMDF driver with MSBuild against those packages; no installed WDK or EWDK is used.
4. Builds elmodem-drvinst.exe (packaging\windows\drvinst).
5. Writes the bundle: driver\virtualserial2um.inf + VirtualSerial2um.dll, elmodem-drvinst.exe, licenses,
   PROTOCOL.md, SHA256SUMS. Nothing is signed: elmodem-drvinst signs the catalog on the user's machine,
   so no build machine ever holds a signing key.

Needs Visual Studio 2022 17.11+ (or Build Tools) with the C++ x64 tools and the Windows Driver Kit
component (Component.Microsoft.Windows.DriverKit: the MSBuild integration only; headers, libraries and
tools come from the pinned NuGet packages), Python 3 and Git. GitHub's windows-2022/2025 images have it.
-MSBuild overrides the MSBuild found through vswhere.
#>
param([string]$Out = (Join-Path $PSScriptRoot '..\..\build\windows-driver'),
      [string]$Work = (Join-Path ([IO.Path]::GetTempPath()) ('elmodem-driver-' + [guid]::NewGuid())),
      [string]$MSBuild)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$repo = Resolve-Path (Join-Path $here '..\..')
$nugetUrl = 'https://dist.nuget.org/win-x86-commandline/v6.11.1/nuget.exe'
$nugetSha256 = 'C0DDC9CB0633C4607DA7E8028EB4F91248C8B74E45A68B0C79FCFA7D78C2A481'

function Step($m) { Write-Host "[build-driver] $m" }
function Need($ok, $m) { if (-not $ok) { throw $m } }

New-Item -ItemType Directory -Force $Work | Out-Null
$src = Join-Path $Work 'src'

Step 'reconstructing driver source'
& python (Join-Path $here 'prepare_source.py') $src
Need ($LASTEXITCODE -eq 0) 'prepare_source.py failed'
Copy-Item (Join-Path $here 'nuget\packages.config'), (Join-Path $here 'nuget\Directory.Build.props') $src

Step 'restoring the pinned WDK/SDK'
$nuget = Join-Path $Work 'nuget.exe'
Invoke-WebRequest -UseBasicParsing $nugetUrl -OutFile $nuget
Need ((Get-FileHash $nuget -Algorithm SHA256).Hash -eq $nugetSha256) 'nuget.exe does not match its pinned SHA-256'
& $nuget restore (Join-Path $src 'packages.config') -PackagesDirectory (Join-Path $src 'packages') -NonInteractive
Need ($LASTEXITCODE -eq 0) 'nuget restore failed'

if ($MSBuild) { $msbuild = $MSBuild } else {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 Component.Microsoft.Windows.DriverKit -property installationPath
    Need $vs 'no Visual Studio with the C++ x64 tools and the Windows Driver Kit component found'
    $msbuild = Join-Path $vs 'MSBuild\Current\Bin\amd64\MSBuild.exe'
}

Step 'building the driver'
& $msbuild (Join-Path $src 'VirtualSerial.sln') /t:Rebuild /p:Configuration=Release /p:Platform=x64 /p:SignMode=Off /v:minimal /nologo
Need ($LASTEXITCODE -eq 0) 'driver build failed'
$built = Join-Path $src 'ComPort\x64\Release\VirtualSerial2um'
foreach ($f in 'virtualserial2um.inf', 'VirtualSerial2um.dll') { Need (Test-Path (Join-Path $built $f)) "missing build output $f" }
# Prove the pinned kit was used, not an installed WDK: the compiler's include paths come from .\packages.
$tlog = Get-ChildItem (Join-Path $src 'ComPort') -Recurse -Filter 'CL.command.1.tlog' | Select-Object -First 1
$cl = [IO.File]::ReadAllText($tlog.FullName, [Text.Encoding]::Unicode)
Need ($cl -imatch 'packages\\Microsoft\.Windows\.WDK\.x64\.10\.0\.26100\.6584\\c\\Include') 'the build did not use the pinned NuGet WDK headers'
Need ($cl -imatch 'packages\\Microsoft\.Windows\.SDK\.CPP\.10\.0\.26100\.6584\\c\\Include') 'the build did not use the pinned NuGet SDK headers'
Need ($cl -inotmatch 'Windows Kits\\10\\Include') 'an installed Windows Kit leaked into the include path'

Step 'building elmodem-drvinst'
$drvinst = Join-Path $repo 'packaging\windows\drvinst'
& cmd /c "`"$drvinst\build.cmd`""
Need ($LASTEXITCODE -eq 0) 'elmodem-drvinst build failed'

Step "assembling $Out"
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
New-Item -ItemType Directory -Force (Join-Path $Out 'driver') | Out-Null
Copy-Item (Join-Path $built 'virtualserial2um.inf'), (Join-Path $built 'VirtualSerial2um.dll') (Join-Path $Out 'driver')
Copy-Item (Join-Path $drvinst 'out\elmodem-drvinst.exe') $Out
Copy-Item (Join-Path $here 'LICENSE') (Join-Path $Out 'LICENSE-driver-MS-PL.txt')
Copy-Item (Join-Path $repo 'LICENSE') (Join-Path $Out 'LICENSE-elmodem-drvinst-GPL-3.0.txt')
Copy-Item (Join-Path $here 'PROTOCOL.md'), (Join-Path $here 'README.md') $Out
$sums = Get-ChildItem $Out -Recurse -File | Sort-Object FullName | ForEach-Object {
    '{0}  {1}' -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.FullName.Substring((Resolve-Path $Out).Path.Length + 1).Replace('\', '/') }
Set-Content (Join-Path $Out 'SHA256SUMS') $sums -Encoding ascii

Step 'checks'
$status = & (Join-Path $Out 'elmodem-drvinst.exe') status | Out-String
Need ($LASTEXITCODE -eq 0 -and ($status | ConvertFrom-Json).PSObject.Properties.Name -contains 'ports') 'elmodem-drvinst status did not produce its JSON'
Need (-not (Get-ChildItem $Out -Recurse -Include *.cat, *.cer, *.pfx)) 'the bundle must not contain a catalog, certificate or key'
$sums
Step 'done'
