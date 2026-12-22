; SPDX-License-Identifier: MS-PL
; Copyright (c) 2026 Don Fanning
;
; El-Modem Virtual COM Driver: the separate Windows installer (Inno Setup 6.1+).
;
; It installs the unsigned bundle that build_driver.ps1 produces and runs elmodem-drvinst, which signs the
; package for this machine only (a fresh certificate whose private key is deleted before the certificate is
; trusted), stages it and creates the COM ports. Uninstalling runs elmodem-drvinst remove, which takes away
; the ports, the package and that certificate. Nothing in this installer is signed with a project key.
;
;   iscc /DBundleDir=<build_driver.ps1 -Out> /DAppVersion=1.0.0 /DOutputDir=<dir> el-modem-driver.iss
;
; Silent use:  setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART [/PORTS=N]   (N = 1..16, default 1)
; Exit codes:  0 ok, 3010 ok but Windows wants a restart (with /NORESTART), 10 the driver did not install
;              (elmodem-drvinst failed; see /LOG), others as Inno Setup documents.
#ifndef BundleDir
  #error BundleDir (the output of build_driver.ps1) is required
#endif
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif

[Setup]
; Its own product, separate from El-Modem itself ({6C1D55D0-...}).
AppId={{0F4B7C2E-9D13-4E8A-B6A1-5E2C7D9F3A64}
AppName=El-Modem Virtual COM Driver
AppVersion={#AppVersion}
AppPublisher=El-Modem project
DefaultDirName={autopf}\El-Modem Virtual COM Driver
DisableProgramGroupPage=yes
DisableDirPage=auto
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
PrivilegesRequired=admin
OutputDir={#OutputDir}
OutputBaseFilename=el-modem-driver-{#AppVersion}-windows-x86_64-setup
Compression=lzma2
SolidCompression=yes
LicenseFile={#BundleDir}\LICENSE-driver-MS-PL.txt
UninstallDisplayName=El-Modem Virtual COM Driver
SetupLogging=yes

[Files]
; The exact bundle, file by file: never a wildcard, so nothing unreviewed can ride along.
Source: "{#BundleDir}\driver\virtualserial2um.inf"; DestDir: "{app}\driver"; Flags: ignoreversion
Source: "{#BundleDir}\driver\VirtualSerial2um.dll"; DestDir: "{app}\driver"; Flags: ignoreversion
Source: "{#BundleDir}\elmodem-drvinst.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BundleDir}\LICENSE-driver-MS-PL.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BundleDir}\LICENSE-elmodem-drvinst-AGPL-3.0.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BundleDir}\PROTOCOL.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BundleDir}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#BundleDir}\SHA256SUMS"; DestDir: "{app}"; Flags: ignoreversion

[Code]
const
  DrvinstFailed = 10;
  (* El-Modem's own installer: 0.5.0-rc1 put a test-signed driver and the script that removes it under
    {app}\driver. *)
  ElModemUninstallKey = 'SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\{6C1D55D0-6B0C-4E4F-9A55-4C0A1E5B7A21}_is1';

var
  PortsPage: TInputQueryWizardPage;
  Ports: Integer;
  DriverFailed, RestartWanted, UninstallRestart: Boolean;

{ Run elmodem-drvinst with its output in the setup log. Returns its exit code, or -1 if it did not start. }
function Drvinst(const Args: String): Integer;
var
  Output: String;
  Raw: AnsiString;
begin
  Output := ExpandConstant('{tmp}\drvinst-output.txt');
  if not Exec(ExpandConstant('{cmd}'), '/C ""' + ExpandConstant('{app}\elmodem-drvinst.exe') + '" ' + Args +
              ' > "' + Output + '" 2>&1"', '', SW_HIDE, ewWaitUntilTerminated, Result) then
    Result := -1;
  if LoadStringFromFile(Output, Raw) then Log('elmodem-drvinst ' + Args + ':' + #13#10 + String(Raw));
  Log('elmodem-drvinst ' + Args + ': exit ' + IntToStr(Result));
end;

{ The number of ports already present (an upgrade keeps them), from the installed helper's status. }
function ExistingPorts: Integer;
var
  Code, P: Integer;
  Output, Json: String;
  Raw: AnsiString;
begin
  Result := 0;
  if not FileExists(ExpandConstant('{app}\elmodem-drvinst.exe')) then Exit;
  Output := ExpandConstant('{tmp}\drvinst-status.json');
  if not Exec(ExpandConstant('{cmd}'), '/C ""' + ExpandConstant('{app}\elmodem-drvinst.exe') + '" status > "' +
              Output + '""', '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then Exit;
  if not LoadStringFromFile(Output, Raw) then Exit;
  Json := String(Raw);
  P := Pos('"instance_id"', Json);
  while P > 0 do
  begin
    Result := Result + 1;
    Delete(Json, 1, P + 12);
    P := Pos('"instance_id"', Json);
  end;
end;

function ParsePorts(const S: String): Integer;
begin
  Result := StrToIntDef(Trim(S), 0);
  if (Result < 1) or (Result > 16) then Result := 0;
end;

procedure InitializeWizard();
begin
  PortsPage := CreateInputQueryPage(wpSelectDir, 'Virtual COM ports',
    'How many El-Modem COM ports should this computer have?',
    'Each port is a COM port that terminal programs open like a hardware modem. Each one connects to its ' +
    'own El-Modem (pipe ElModemSerial, ElModemSerial2, ...). Ports already installed are kept.' + #13#10#13#10 +
    'Installing creates a certificate for this computer only and signs the driver with it. Its private key ' +
    'is deleted before the certificate is trusted, so it can never sign anything else. Uninstalling removes ' +
    'the ports, the driver and the certificate.');
  PortsPage.Add('Number of ports (1-16):', False);
  PortsPage.Values[0] := ExpandConstant('{param:PORTS|1}');
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (PortsPage <> nil) and (CurPageID = PortsPage.ID) and (ParsePorts(PortsPage.Values[0]) = 0) then
  begin
    MsgBox('Enter a number of ports from 1 to 16.', mbError, MB_OK);
    Result := False;
  end;
end;

function InitializeSetup(): Boolean;
begin
  Result := True;
  if ParsePorts(ExpandConstant('{param:PORTS|1}')) = 0 then
  begin
    Log('/PORTS must be 1..16');
    if not WizardSilent then MsgBox('/PORTS must be a number from 1 to 16.', mbError, MB_OK);
    Result := False;
  end;
end;

(* El-Modem 0.5.0-rc1's uninstaller runs its {app}\driver\uninstall_driver.ps1 when present, and that script
  removes every VirtualSerial2um device and package, which now means ours. This driver has just replaced
  rc1's (elmodem-drvinst retired its certificate and package), so take rc1's driver files out of its install
  directory: its uninstaller then skips the driver step. *)
procedure RetireRc1DriverFiles();
var
  Dir: String;
  Names: TArrayOfString;
  I: Integer;
begin
  if not RegQueryStringValue(HKLM64, ElModemUninstallKey, 'InstallLocation', Dir) then Exit;
  Dir := AddBackslash(Dir) + 'driver';
  if not DirExists(Dir) then Exit;
  SetArrayLength(Names, 6);
  Names[0] := 'uninstall_driver.ps1'; Names[1] := 'install_driver.ps1'; Names[2] := 'ElModemTestSigning.cer';
  Names[3] := 'wudf.cat'; Names[4] := 'virtualserial2um.inf'; Names[5] := 'VirtualSerial2um.dll';
  for I := 0 to GetArrayLength(Names) - 1 do
    if FileExists(Dir + '\' + Names[I]) then
    begin
      if DeleteFile(Dir + '\' + Names[I]) then Log('Removed rc1 driver file ' + Dir + '\' + Names[I])
      else Log('Could not remove rc1 driver file ' + Dir + '\' + Names[I]);
    end;
  RemoveDir(Dir);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code, Existing: Integer;
begin
  if CurStep <> ssPostInstall then Exit;
  if WizardSilent then Ports := ParsePorts(ExpandConstant('{param:PORTS|1}'))
  else Ports := ParsePorts(PortsPage.Values[0]);
  Existing := ExistingPorts;
  if Existing > Ports then
  begin
    Log(IntToStr(Existing) + ' ports are installed; keeping them (asked for ' + IntToStr(Ports) + ')');
    Ports := Existing;
  end;
  Code := Drvinst('install --package "' + ExpandConstant('{app}\driver') + '" --ports ' + IntToStr(Ports));
  if Code = 3 then RestartWanted := True
  else if Code <> 0 then
  begin
    DriverFailed := True;
    if not WizardSilent then
      MsgBox('The driver could not be installed (elmodem-drvinst exit ' + IntToStr(Code) + '). ' +
             'The setup log has the details.', mbError, MB_OK);
    Exit;
  end;
  RetireRc1DriverFiles;
end;

function NeedRestart(): Boolean;
begin
  Result := RestartWanted;
end;

{ Inno itself reports no restart in its exit code; say it the way MSI does. }
function GetCustomSetupExitCode(): Integer;
begin
  Result := 0;
  if DriverFailed then Result := DrvinstFailed
  else if RestartWanted then Result := 3010;
end;

(* Before Inno deletes {app}: elmodem-drvinst lives there. *)
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Code: Integer;
begin
  if CurUninstallStep <> usUninstall then Exit;
  Code := Drvinst('remove');
  if Code = 3 then UninstallRestart := True
  else if Code <> 0 then
  begin
    Log('elmodem-drvinst remove failed (exit ' + IntToStr(Code) + ')');
    if not UninstallSilent then
      MsgBox('The driver could not be removed completely (elmodem-drvinst exit ' + IntToStr(Code) + '). ' +
             'Run "' + ExpandConstant('{app}\elmodem-drvinst.exe') + ' remove" from an administrator prompt ' +
             'before deleting it.', mbError, MB_OK);
  end;
end;

function UninstallNeedRestart(): Boolean;
begin
  Result := UninstallRestart;
end;
