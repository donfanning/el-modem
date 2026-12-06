# elmodem-drvinst: per-machine signing and install for the virtual COM driver

`elmodem-drvinst.exe` installs the El-Modem UMDF virtual COM driver
(`packaging/windows-driver/`) on a stock Windows 10/11 x64 machine with Secure
Boot on, test signing off and Memory Integrity on. It needs no project signing
key and no WDK tools (no `devcon`, `inf2cat` or `signtool`).

The driver package ships **unsigned**: the INF and the DLL. At install time the
helper signs it for this one machine:

1. A fresh RSA-3072 key (CNG machine key, non-exportable) and a self-signed
   code-signing certificate, `CN=El-Modem local driver <install GUID>`, valid
   10 years.
2. The catalog the INF names (`CatalogFile=`), covering the INF and the files in
   `[SourceDisksFiles]`: SHA-256, Windows 10 x64 OS attribute. It's built
   through the documented makecat API (`CryptCATCDFOpen`) and signed with
   `SignerSignEx`.
3. **The private key is deleted, and the helper proves it is gone.** The
   certificate can then never sign anything else, and no key exists anywhere
   that could be leaked.
4. The certificate goes into LocalMachine `Root` and `TrustedPublisher`, and
   both are read back.
5. The package is staged in the driver store and N root-enumerated ports are
   created. Each port gets its own pipe name (`ElModemSerial`,
   `ElModemSerial2`, …) in `Device Parameters\ElModemPipeName`. The name is
   written **before** the port first starts; writing it after start is the
   `CM_PROB_FAILED_ADD` trap.
6. The certificate thumbprint and the oem INF name are recorded in
   `HKLM\SOFTWARE\El-Modem\Driver`. `remove` deletes exactly that certificate
   and nothing else.

This is the model Zadig/libwdi uses. The helper is an independent
implementation against the same Win32 APIs; no libwdi code is included.

## Commands

```text
elmodem-drvinst install [--package DIR] [--ports N]   # default DIR: .\driver next to the exe; N = 1
elmodem-drvinst add-port                               # one more port, next free pipe name
elmodem-drvinst remove-port                            # removes the port with the highest pipe number
elmodem-drvinst remove                                 # ports, packages for our hardware ID, our certificate
elmodem-drvinst status                                 # JSON on stdout; does not need elevation
```

All commands except `status` need an elevated prompt. Progress goes to stderr.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | ok |
| 1 | failed |
| 2 | usage |
| 3 | ok, but Windows asks for a reboot |

Running `install` again upgrades the installation:
- a new key, certificate and catalog are made;
- the existing ports move to the new package;
- the previous package and the previous certificate are removed.

## Build

Run `build.cmd` (Visual Studio 2019+ Build Tools with the C++ x64 tools and a
Windows 10/11 SDK). It writes `out\elmodem-drvinst.exe`.

## Qualified

On 2026-11-29 the helper was tested in clean Hyper-V VMs (Gen2, Secure Boot on, test signing off, Memory Integrity running) with `lab/windows-installer/clean-vm/`. Each run used an unsigned INF+DLL package and went through `install --ports 2`, then 64 KiB byte-exact round trips on both ports, then `add-port`, `remove-port` and `remove`.

The run checked that:
- the catalog in the driver store verifies `Valid` against the new certificate;
- no private key is left behind;
- `remove` leaves an unrelated certificate in place.

| OS | Result |
|---|---|
| Windows 11 Pro 24H2 (26100) | passed |
| Windows 10 Pro 22H2 (19045) | passed; upgrade also passed |

The upgrade test ran `install --ports 2` twice:
- the second run moved both ports to the new package and kept COM3/COM4;
- it removed the first certificate from both stores;
- it left no key behind;
- byte-exact data still flowed on both ports afterwards.
