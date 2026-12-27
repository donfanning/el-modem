; El-Modem Windows installer (Inno Setup 6.1+).
; Does NOT contain Microsoft's runtime. If the Visual C++ Redistributable 2015-2022 (x64) is missing or
; too old, it is downloaded from Microsoft at install time, checked for a valid Microsoft Authenticode
; signature, then run. See lab/WINDOWS_ATTRIBUTION_2026_10_13.md.
;
; iscc /DSourceDir=<extracted candidate archive> /DAppVersion=1.0.0 /DOutputDir=<dir> el-modem.iss
;
; The virtual COM driver is not in here: it is its own installer, El-Modem Virtual COM Driver
; (packaging/windows-driver/el-modem-driver.iss).
#ifndef SourceDir
  #error SourceDir (extracted el-modem-*-windows-x86_64 archive) is required
#endif
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif

[Setup]
AppId={{6C1D55D0-6B0C-4E4F-9A55-4C0A1E5B7A21}
AppName=El-Modem
AppVersion={#AppVersion}
AppPublisher=El-Modem project
DefaultDirName={autopf}\El-Modem
DefaultGroupName=El-Modem
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
PrivilegesRequired=admin
OutputDir={#OutputDir}
OutputBaseFilename=el-modem-{#AppVersion}-windows-x86_64-setup
Compression=lzma2
SolidCompression=yes
LicenseFile={#SourceDir}\LICENSE
UninstallDisplayName=El-Modem
DisableProgramGroupPage=yes

[Files]
Source: "{#SourceDir}\el-modem.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\NOTICE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\CREDITS.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\README.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\MANIFEST.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\docs\*"; DestDir: "{app}\docs"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceDir}\third-party\*"; DestDir: "{app}\third-party"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceDir}\packaging\*"; DestDir: "{app}\packaging"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SourceDir}\qualification\*"; DestDir: "{app}\qualification"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist

[InstallDelete]
; 0.5.0-rc1 shipped a test-signed driver in {app}\driver. The virtual COM driver is now its own installer
; (El-Modem Virtual COM Driver); PrepareToInstall removes rc1's driver before these files go.
Type: filesandordirs; Name: "{app}\driver"

[UninstallDelete]
; Setup removes only a folder it created itself. One that was there before (from an older version, say) stayed behind
; empty. Anything a user put in it stays, and the folder with it.
Type: dirifempty; Name: "{app}"

[Icons]
; El-Modem is a terminal application: the shortcut opens it in a console window.
Name: "{group}\El-Modem"; Filename: "{app}\el-modem.exe"
Name: "{group}\Uninstall El-Modem"; Filename: "{uninstallexe}"

[Code]
const
  VCRedistUrl = 'https://aka.ms/vs/17/release/vc_redist.x64.exe';
  VCRegistryKey = 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64';
  MinimumMinor = 40;   { 14.40 = Visual Studio 2022 17.10; the runtime the frozen build was checked with }
  { Written by elmodem-drvinst (El-Modem Virtual COM Driver) while its driver is installed. }
  DriverRecordKey = 'SOFTWARE\El-Modem\Driver';

function VCRuntimeCurrent: Boolean;
var
  Installed, Major, Minor: Cardinal;
begin
  Result := False;
  if RegQueryDWordValue(HKLM64, VCRegistryKey, 'Installed', Installed) and (Installed = 1) and
     RegQueryDWordValue(HKLM64, VCRegistryKey, 'Major', Major) and
     RegQueryDWordValue(HKLM64, VCRegistryKey, 'Minor', Minor) then
    Result := (Major > 14) or ((Major = 14) and (Minor >= MinimumMinor));
end;

function SignedByMicrosoft(const FileName: String): Boolean;
var
  Code: Integer;
  Script, ScriptFile, Report, Outcome: String;
  Raw: AnsiString;
begin
  { The download URL is a moving target, so a pinned hash is impossible. Require a valid
    Authenticode signature whose signer is Microsoft Corporation instead. The check runs from a
    script file (no command-line quoting), with the machine module path (a PowerShell 7 parent otherwise leaks its modules into Windows PowerShell 5.1), and the verdict is logged so a refusal can be diagnosed. }
  ScriptFile := ExpandConstant('{tmp}\check-signature.ps1');
  Report := ExpandConstant('{tmp}\signature-check.txt');
  Script :=
    'param([string]$File, [string]$Report)' + #13#10 +
    '$env:PSModulePath = [Environment]::GetEnvironmentVariable("PSModulePath", "Machine")' + #13#10 +
    '$ErrorActionPreference = "Stop"' + #13#10 +
    'try {' + #13#10 +
    '  $s = Get-AuthenticodeSignature -LiteralPath $File' + #13#10 +
    '  $subject = "(none)"' + #13#10 +
    '  if ($s.SignerCertificate) { $subject = $s.SignerCertificate.Subject }' + #13#10 +
    '  "$($s.Status)|$subject" | Out-File -LiteralPath $Report -Encoding ascii' + #13#10 +
    '  if ($s.Status -eq "Valid" -and $subject -match "O=Microsoft Corporation") { exit 0 } else { exit 1 }' + #13#10 +
    '} catch { "error|$($_.Exception.Message)" | Out-File -LiteralPath $Report -Encoding ascii; exit 2 }' + #13#10;
  SaveStringToFile(ScriptFile, Script, False);
  Result := Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
                 '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + ScriptFile + '" "' + FileName + '" "' + Report + '"',
                 '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
  Outcome := '(no report)';
  if LoadStringFromFile(Report, Raw) then Outcome := Trim(String(Raw));
  Log('Runtime installer signature check: exit ' + IntToStr(Code) + ', ' + Outcome);
end;

function InstallVCRuntime(var NeedsRestart: Boolean): String;
var
  Target: String;
  Code: Integer;
  Started: Boolean;
begin
  Result := '';
  try
    DownloadTemporaryFile(VCRedistUrl, 'vc_redist.x64.exe', '', nil);
  except
    Result := 'Could not download the Microsoft Visual C++ Redistributable (' + GetExceptionMessage + '). ' +
              'Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe and run this setup again.';
    Exit;
  end;
  Target := ExpandConstant('{tmp}\vc_redist.x64.exe');
  if not SignedByMicrosoft(Target) then
  begin
    Result := 'The downloaded runtime installer does not carry a valid Microsoft signature, so it was not run.';
    Exit;
  end;
  Started := Exec(Target, '/install /quiet /norestart', '', SW_HIDE, ewWaitUntilTerminated, Code);
  Log('Microsoft Visual C++ Redistributable installer: started=' + IntToStr(Integer(Started)) + ', exit code ' + IntToStr(Code));
  if not Started then
    Result := 'Could not start the Microsoft Visual C++ Redistributable installer.'
  else if (Code = 3010) or (Code = 1641) then
    NeedsRestart := True
  else if (Code <> 0) and (Code <> 1638) then   { 1638: a newer version is already installed }
    Result := 'The Microsoft Visual C++ Redistributable installer failed (exit code ' + IntToStr(Code) + ').';
end;

(* Upgrading over 0.5.0-rc1: it installed a test-signed driver and trusted its project test-signing
  certificate, whose private key lived on a build machine. Remove both with rc1's own script, which is still
  in {app}\driver, unless El-Modem Virtual COM Driver is installed: it has already replaced rc1's driver and
  retired that certificate (and rc1's script would remove its ports too). *)
procedure RemoveRc1Driver();
var
  Script: String;
  Code: Integer;
begin
  Script := ExpandConstant('{app}\driver\uninstall_driver.ps1');
  if not FileExists(Script) then Exit;
  if RegKeyExists(HKLM64, DriverRecordKey) then
  begin
    Log('El-Modem Virtual COM Driver is installed; leaving its ports alone and deleting rc1''s driver files.');
    Exit;
  end;
  if not WizardSilent then
    MsgBox('This computer has the test-signed virtual COM driver from El-Modem 0.5.0-rc1. Setup removes it ' +
           'now, together with the test certificate it trusted.' + #13#10#13#10 +
           'For an El-Modem COM port, install El-Modem Virtual COM Driver afterwards.', mbInformation, MB_OK);
  if Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
          '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + Script + '" -DriverPackage "' +
          ExpandConstant('{app}\driver') + '"', '', SW_HIDE, ewWaitUntilTerminated, Code) then
    Log('rc1 driver and test certificate removal: exit ' + IntToStr(Code))
  else
    Log('rc1 driver removal did not start: ' + SysErrorMessage(Code));
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Problem: String;
begin
  Result := '';
  RemoveRc1Driver;
  { /ForceVCRedist=1 exercises the download path even when a current runtime is present (used by CI). }
  if (not VCRuntimeCurrent) or (ExpandConstant('{param:ForceVCRedist|0}') = '1') then
  begin
    Problem := InstallVCRuntime(NeedsRestart);
    if Problem <> '' then
    begin
      if WizardSilent then
        Result := Problem
      else if MsgBox(Problem + #13#10#13#10 + 'Continue installing El-Modem anyway? It will not start until the ' +
                     'Microsoft Visual C++ Redistributable 2015-2022 (x64) is installed.', mbError, MB_YESNO) = IDNO then
        Result := Problem;
    end;
  end;
end;
