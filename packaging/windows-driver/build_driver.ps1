# SPDX-License-Identifier: MS-PL
# Copyright (c) 2026 Don Fanning
<#
.SYNOPSIS
Build the El-Modem virtual COM driver bundle from source with a pinned WDK, unsigned.

.DESCRIPTION
1. Reconstructs the driver source (prepare_source.py: pinned Microsoft files + overlay, hash-checked).
2. Takes the WDK and SDK from one of two places, never a mix:
   -Ewdk DIR  a mounted or unpacked Enterprise WDK. Use this for anything that is released: its license
              has Microsoft's regular terms for distributing programs built with it.
   default    the pinned NuGet packages (nuget\packages.config), restored with a hash-pinned nuget.exe.
              For compile checks only: that WDK package has pre-release license terms, which do not
              mention distributing what is built with it.
3. Builds the UMDF driver with MSBuild and fails if headers from anywhere else reached the compiler.
4. Builds elmodem-drvinst.exe (packaging\windows\drvinst).
5. Writes the bundle: driver\virtualserial2um.inf + VirtualSerial2um.dll, elmodem-drvinst.exe, licenses,
   PROTOCOL.md, SHA256SUMS. Nothing is signed: elmodem-drvinst signs the catalog on the user's machine,
   so no build machine ever holds a signing key.

With -Ewdk, only Python 3 and Git are needed besides the EWDK. Without it, this needs Visual Studio 2022 17.11+ (or Build Tools) with the C++ x64 tools and the Windows Driver Kit
component (Component.Microsoft.Windows.DriverKit: the MSBuild integration only; headers, libraries and
tools come from the pinned NuGet packages), Python 3 and Git. GitHub's windows-2022/2025 images have it.
-MSBuild overrides the MSBuild found through vswhere.
#>
param([string]$Out = (Join-Path $PSScriptRoot '..\..\build\windows-driver'),
      [string]$Work = (Join-Path ([IO.Path]::GetTempPath()) ('elmodem-driver-' + [guid]::NewGuid())),
      [string]$MSBuild,
      [string]$Ewdk)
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

if ($Ewdk) {
Step 'setting up the Enterprise WDK'
$Ewdk = (Resolve-Path -LiteralPath $Ewdk).Path.TrimEnd('\')
$setup = Join-Path $Ewdk 'BuildEnv\SetupBuildEnv.cmd'
Need (Test-Path -LiteralPath $setup) "no Enterprise WDK at $Ewdk"
foreach ($v in 'INCLUDE', 'LIB', 'LIBPATH', 'WindowsSdkDir', 'WDKContentRoot') { [Environment]::SetEnvironmentVariable($v, $null) }
& cmd /c "call `"$setup`" amd64 >nul 2>&1 & set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2]) } }
Need ($env:INCLUDE -and $env:INCLUDE.IndexOf($Ewdk, [StringComparison]::OrdinalIgnoreCase) -ge 0) 'SetupBuildEnv.cmd did not set up the EWDK'
$msbuild = (Get-Command MSBuild.exe -CommandType Application | Select-Object -First 1).Source
Need ($msbuild.StartsWith($Ewdk, [StringComparison]::OrdinalIgnoreCase)) "MSBuild is not the EWDK's: $msbuild"
} else {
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
}

Step 'building the driver'
& $msbuild (Join-Path $src 'VirtualSerial.sln') /t:Rebuild /p:Configuration=Release /p:Platform=x64 /p:SignMode=Off /v:minimal /nologo
Need ($LASTEXITCODE -eq 0) 'driver build failed'
$built = Join-Path $src 'ComPort\x64\Release\VirtualSerial2um'
foreach ($f in 'virtualserial2um.inf', 'VirtualSerial2um.dll') { Need (Test-Path (Join-Path $built $f)) "missing build output $f" }
# Prove the chosen kit was used and nothing else: look at the compiler's include paths.
$tlog = Get-ChildItem (Join-Path $src 'ComPort') -Recurse -Filter 'CL.command.1.tlog' | Select-Object -First 1
$cl = [IO.File]::ReadAllText($tlog.FullName, [Text.Encoding]::Unicode)
if ($Ewdk) {
$kit = [regex]::Escape($Ewdk)
Need ($cl -imatch "$kit[^;`"]*Windows Kits\\10\\+Include") 'the build did not use the EWDK headers'
Need (($cl -ireplace $kit, 'EWDK') -inotmatch '[A-Z]:\\[^;"]*Windows Kits\\10\\+Include') 'an installed Windows Kit leaked into the include path'
} else {
Need ($cl -imatch 'packages\\Microsoft\.Windows\.WDK\.x64\.10\.0\.26100\.6584\\c\\Include') 'the build did not use the pinned NuGet WDK headers'
Need ($cl -imatch 'packages\\Microsoft\.Windows\.SDK\.CPP\.10\.0\.26100\.6584\\c\\Include') 'the build did not use the pinned NuGet SDK headers'
Need ($cl -inotmatch 'Windows Kits\\10\\Include') 'an installed Windows Kit leaked into the include path'
}

Step 'building elmodem-drvinst'
if ($Ewdk) {
    # SetupBuildEnv.cmd lists only the compiler's own headers and libraries; add the same EWDK's SDK for cl.exe.
    $kits = Join-Path $Ewdk 'Program Files\Windows Kits\10'
    $sdk = (Get-ChildItem (Join-Path $kits 'Include') -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'um\windows.h') } | Sort-Object Name | Select-Object -Last 1).Name
    Need $sdk 'the EWDK has no SDK headers'
    $env:INCLUDE += ';' + (('ucrt', 'shared', 'um' | ForEach-Object { "$kits\Include\$sdk\$_" }) -join ';')
    $env:LIB += ';' + (('ucrt', 'um' | ForEach-Object { "$kits\Lib\$sdk\$_\x64" }) -join ';')
}
$drvinst = Join-Path $repo 'packaging\windows\drvinst'
& cmd /c "`"$drvinst\build.cmd`""
Need ($LASTEXITCODE -eq 0) 'elmodem-drvinst build failed'

Step "assembling $Out"
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
New-Item -ItemType Directory -Force (Join-Path $Out 'driver') | Out-Null
Copy-Item (Join-Path $built 'virtualserial2um.inf'), (Join-Path $built 'VirtualSerial2um.dll') (Join-Path $Out 'driver')
Copy-Item (Join-Path $drvinst 'out\elmodem-drvinst.exe') $Out
Copy-Item (Join-Path $here 'LICENSE') (Join-Path $Out 'LICENSE-driver-MS-PL.txt')
Copy-Item (Join-Path $repo 'LICENSE') (Join-Path $Out 'LICENSE-elmodem-drvinst-AGPL-3.0.txt')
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
