# The El-Modem virtual COM driver on Windows

The El-Modem Virtual COM Driver gives Windows real COM ports (`COM3`, `COM4`, ...) with El-Modem behind
them. A terminal program, a BBS door or a PPP dialer opens the port as it would a hardware external modem;
El-Modem answers on the other side. It replaces the older arrangement of com0com plus a TCP redirector:
there is no peer port and no third-party software.

The port carries the whole RS-232 interface of an external modem, both ways:

| Direction | Lines |
| --- | --- |
| terminal → El-Modem | DTR, RTS, BREAK, line settings (baud, data bits, parity, stop bits), port open/close |
| El-Modem → terminal | DCD, DSR, CTS, RI, BREAK |

The driver does with them what a UART driver does: CTS/DSR/DCD output flow control holds writes, RTS/DTR
handshake drops the line when the receive buffer fills, XON/XOFF works, `WaitCommEvent` reports
`EV_RLSD`/`EV_RING`/`EV_CTS`/`EV_DSR`/`EV_BREAK`, and no call reports an invented state. El-Modem acts on
them like a modem: `&D` on DTR, `&C` drives DCD, `&S` drives DSR, `&K3` is RTS/CTS, `RING` pulses RI.

The driver is a UMDF2 (user-mode) driver derived from Microsoft's `serial/VirtualSerial2` sample. It runs
inside `WUDFHost.exe`, not in the kernel. It is a separate download from El-Modem, under the Microsoft
Public License; [its source](../packaging/windows-driver/README.md) is reconstructed from pinned Microsoft
files plus a reviewed overlay.

## Install

Run `el-modem-driver-<version>-windows-x86_64-setup.exe` as an administrator and choose how many ports
you want (1 to 16). Ports already installed are kept. Windows 10 and 11, x64.

Silent install:

```text
el-modem-driver-<version>-windows-x86_64-setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /PORTS=2
```

| Exit code | Meaning |
| --- | --- |
| 0 | installed |
| 3010 | installed; Windows asks for a restart to finish |
| 10 | the driver did not install: the setup log (`/LOG=file`) has `elmodem-drvinst`'s output |
| other | as [Inno Setup documents](https://jrsoftware.org/ishelp/index.php?topic=setupexitcodes) |

Then run El-Modem with the `pipe` serial backend:

```text
el-modem --serial-backend pipe --modems 1
```

and point the terminal program at the COM port (see [Check](#check) for its number).

### Several ports

Each port reaches its own El-Modem through its own named pipe: the first port uses `ElModemSerial`, the
next `ElModemSerial2`, then `ElModemSerial3`, and so on. One El-Modem runs as many modems as you have
ports; each new modem takes the next pipe:

```text
el-modem --serial-backend pipe --modems 2
```

Modem 1 then answers on the first port and modem 2 on the second. To put a modem on one particular port,
name its pipe: `--serial-device ElModemSerial2` (or set it in the TUI's instance dialog).

To change the number of ports later, run the installer again, or from an administrator prompt in the
install directory (`C:\Program Files\El-Modem Virtual COM Driver`):

```text
elmodem-drvinst add-port
elmodem-drvinst remove-port      (removes the highest-numbered pipe's port)
```

### Check

```text
elmodem-drvinst status
```

prints JSON: whether the driver is installed, the certificate it trusts, and each port with its COM name,
pipe, and Plug and Play state (`"started": true, "problem": 0` is a working port). Device Manager lists the
ports under *Ports (COM & LPT)* as *El-Modem Virtual COM Port (COMn)*.

With no El-Modem running, a port behaves like a COM port with nothing on its cable: DCD, DSR, CTS and RI
are low, nothing answers, and written bytes go nowhere unless flow control holds them. Nothing pretends to
be a modem.

## Uninstall

*Settings → Apps → El-Modem Virtual COM Driver → Uninstall*, or silently with
`unins000.exe /VERYSILENT /SUPPRESSMSGBOXES` in the install directory. It removes the ports, the driver
package and the certificate the install created (`elmodem-drvinst remove`). Each port's COM number is
released for reuse.

## How the driver is signed, and what that means for this computer

Windows only loads a driver whose catalog is signed by a certificate it trusts. This driver is not signed
by Microsoft. It is signed on your computer at install time, the same way [Zadig](https://zadig.akeo.ie/)
installs USB drivers (prior art: libwdi):

1. `elmodem-drvinst` creates a new RSA-3072 key and a self-signed code-signing certificate whose name
   contains a fresh random ID.
2. It builds the catalog over the INF and the driver DLL, and signs it with that key.
3. It **deletes the private key** and checks that it is gone. From then on the certificate can never sign
   anything else, on this computer or any other.
4. It adds the certificate to the computer's *Trusted Root Certification Authorities* and *Trusted
   Publishers* stores, then stages the driver and creates the ports.

What this costs: the certificate is a root of trust on this computer, but only for the one catalog signed
before its key was destroyed. Nobody holds a key that this computer would trust for anything else. No
project signing key exists, so there is none to leak. Some security software reports a new trusted root
certificate when it is added; that is this step. Uninstalling removes the certificate.

The install and the driver were qualified with Secure Boot on, test signing off and Memory Integrity
(HVCI) on, on Windows 11 24H2 (26100) and Windows 10 22H2 (19045), in clean virtual machines.

## Upgrading from El-Modem 0.5.0-rc1

0.5.0-rc1's installer could carry a test-signed driver, and installing it trusted a project test-signing
certificate (*El-Modem Test Signing*) whose private key was held on a build machine. While that
certificate is trusted, this computer accepts anything signed with it. Both installers now remove it:

- **El-Modem Virtual COM Driver** moves rc1's port to the new driver (it keeps its COM number), removes
  rc1's driver package and removes every *El-Modem Test Signing* certificate from both stores.
- **El-Modem** itself no longer carries a driver. Installed over rc1 without the driver installer present,
  it runs rc1's own removal script, which takes away rc1's port, package and certificate; installed after
  the driver installer, it only deletes rc1's leftover driver files.

The new driver speaks a different pipe protocol (version 2, [PROTOCOL.md](../packaging/windows-driver/PROTOCOL.md)),
so it needs this El-Modem, not rc1's.

## Diagnostics

The driver logs to ETW, not to a file. The provider is `ElModem.VirtualCom`,
`{cd605cb3-abe3-51ce-aac9-7b5287b434b3}`; every event names its port and pipe. Nothing is recorded unless
a trace session runs:

```text
logman start vcom -p {cd605cb3-abe3-51ce-aac9-7b5287b434b3} -o vcom.etl -ets
  ... reproduce the problem ...
logman stop vcom -ets
tracerpt vcom.etl -of CSV
```

If a port shows a problem code in `elmodem-drvinst status`, uninstall and install again; the setup log
(`/LOG=file`) records every step `elmodem-drvinst` took.

## Building it yourself

`packaging\windows-driver\build_driver.ps1` builds the unsigned bundle (driver, `elmodem-drvinst.exe`,
licenses, `SHA256SUMS`) from source with Microsoft's Enterprise WDK (`-Ewdk`), and
`packaging\windows-driver\build_driver_installer.ps1` compiles the installer from it. Requirements and
details are in the [driver source README](../packaging/windows-driver/README.md). A bundle you build
installs exactly like the released one: signing happens on the machine that installs it, never at build
time.
