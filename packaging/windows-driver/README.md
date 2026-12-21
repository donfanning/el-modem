# Windows virtual COM driver source — MS-PL

This reviewed overlay reconstructs the modified Windows UMDF2 ComPort project.
No binaries, build outputs, certificates, signing keys or machine credentials
are included. This component (overlay, reconstruction helper and documentation)
is distributed under the Microsoft Public License in [LICENSE](LICENSE),
separately from the AGPL modem runtime. Original Microsoft notices are retained.

Microsoft's baseline is Windows-driver-samples commit
`2dc3fd3a0cc84a2933f2194e7ec0871584979071`, `serial/VirtualSerial2`.
The actual modified project uses ComPort, despite its older README's FakeModem
plan. Source additions/changes are in `overlay.patch`. It reconstructs 16
source/project files after normalizing BOM/encoding, CRLF and final newlines;
source statements are preserved. Baseline and result hashes are explicit in
`source-manifest.json`. This is source reconstruction, not a driver-build or
signature equivalence claim.

```text
python packaging/windows-driver/prepare_source.py /fresh/directory
```

Only 14 pinned source files are fetched; the complete Microsoft repository is
not copied. The resulting standalone project uses the existing WDK solution.
The full MS-PL license is retained in `LICENSE` and copied to output.
This component must not be described as part of the AGPL-licensed DSP core or
covered by proprietary incorporation rights over Microsoft's code. It remains
a separate driver communicating with the modem over a named pipe.

Each port owns one pipe. With no override a port uses `\\.\pipe\ElModemSerial`;
a port can name its own pipe with a `REG_SZ` value `ElModemPipeName` in its own
`Device Parameters` key, which is how more than one port reaches its own modem.
`packaging/windows/drvinst` writes it before the port first starts.

The pipe speaks protocol version 2 ([PROTOCOL.md](PROTOCOL.md)): a message-mode
pipe that carries data and the full RS-232 interface of an external modem.
DTR, RTS, BREAK, the line settings and port open/close go to El-Modem; DCD,
DSR, CTS, RI and BREAK come back. The driver implements what a UART driver does
with them:

- `GET_MODEMSTATUS` reports El-Modem's lines;
- `WAIT_ON_MASK` completes on `EV_RLSD`, `EV_RING`, `EV_CTS`, `EV_DSR`,
  `EV_BREAK`, `EV_RXCHAR`, `EV_RXFLAG` and `EV_TXEMPTY`;
- `SET_HANDFLOW` is honoured: CTS/DSR/DCD output flow control holds writes,
  RTS/DTR handshake drops the line when the receive buffer fills, XON/XOFF
  auto-transmit and auto-receive work;
- reads follow `SERIAL_TIMEOUTS` exactly (total, interval, and both
  immediate-return forms);
- `GET_COMMSTATUS` reports real queue sizes, hold reasons and errors;
- the port is exclusive, and every port has its own state, buffer and timers.

The receive buffer is never overrun. The pipe is read only while a whole
message fits, so a slow application stalls El-Modem's writes instead of losing
bytes.

With no El-Modem on the pipe the port is a COM port with nothing on its cable:
DCD, DSR, CTS and RI read low, and written bytes go nowhere unless output flow
control holds them. The sample's built-in AT responder is gone, so nothing
answers `ATD` with `CONNECT` when no modem is there.

Diagnostics go to ETW (TraceLogging), not to a file. The provider is
`ElModem.VirtualCom`, `{cd605cb3-abe3-51ce-aac9-7b5287b434b3}`; the GUID is
derived from the name, so tools that take a provider name find it. Every event
names its port and pipe. Nothing is recorded unless a trace session is started:

```text
logman start vcom -p {cd605cb3-abe3-51ce-aac9-7b5287b434b3} -o vcom.etl -ets
logman stop vcom -ets
tracerpt vcom.etl -of CSV
```

To change the driver, edit a tree produced by `prepare_source.py`, then run
`python packaging/windows-driver/make_overlay.py <tree>`. It rewrites
`overlay.patch` and the manifest's result hashes, and proves the round trip
by reconstructing into a fresh directory and comparing every file.

## Build and signing

Run the reconstruction command from the repository root with Python 3 and Git
installed. Network access fetches only the pinned baseline files. The destination
must not already exist. Every baseline and resulting source file is hash-checked;
a partial or failed reconstruction does not report PASS.

To build the whole unsigned bundle (driver, `elmodem-drvinst.exe`, licenses, `SHA256SUMS`):

```powershell
packaging\windows-driver\build_driver.ps1 -Out build\windows-driver -Ewdk E:\
```

`-Ewdk` names a mounted or unpacked
[Enterprise WDK](https://learn.microsoft.com/windows-hardware/drivers/download-the-wdk) (qualified with
10.0.26100.6584), which brings its own compiler; Python 3 and Git are the only other needs. **Build
anything you release this way:** the EWDK's license has Microsoft's regular terms, with a section on
distributing the programs you develop.

Without `-Ewdk` the script uses the WDK and SDK from NuGet, pinned in `nuget/packages.config` to the same
version, with `nuget.exe` pinned by SHA-256. That needs Visual Studio 2022 17.11+ (or Build Tools) with the
C++ x64 tools and the Windows Driver Kit component. It is for compile checks only: that NuGet WDK carries
pre-release license terms, which do not mention distributing what is built with it.

Either way the script fails if headers from any other Windows Kit reach the compiler's include path, and
if the bundle contains a catalog, certificate or key. The `windows-driver` workflow runs it on
`windows-2025`, which has no standalone WDK, and checks that `overlay.patch` regenerates to exactly
itself.

CI compiles the bundle and the installer as a check; it publishes neither and does not install the driver. `build_driver_installer.ps1 -Bundle <bundle>
-Version <v> -Out <dir>` checks the bundle against its `SHA256SUMS` and compiles the separate installer,
`el-modem-driver.iss`, which runs `elmodem-drvinst install --ports N` and, on uninstall,
`elmodem-drvinst remove`. Installation is qualified in clean VMs (`lab/windows-installer/clean-vm`):
Windows 11 24H2 and Windows 10 22H2, Secure Boot on, test signing off, Memory Integrity on, including
under UMDF Verifier. A rebuild is not expected to be byte-identical to anyone else's: two builds of
byte-identical source were measured to differ in the PE timestamp and debug-directory regions, so compare
sources rather than binary hashes. No project certificate or signing key exists: the bundle is signed on
the machine that installs it, by a certificate whose key is deleted straight after
([how, and what it costs](../../docs/WINDOWS_DRIVER.md#how-the-driver-is-signed-and-what-that-means-for-this-computer)).
