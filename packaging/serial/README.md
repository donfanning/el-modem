# Linux serial driver

With this driver El-Modem has a real Linux serial port with all its signals: DTR, RTS, DCD, DSR, CTS, RI and
BREAK. Terminal programs open it like a port with a modem attached. El-Modem itself runs without special
rights and never installs or loads the driver. Without it, use the `tcp`, `rfc2217` or `pty` port type.

## Install

### Debian, Ubuntu and systems based on them

Download `el-modem-serial-dkms_<version>_all.deb` from the El-Modem release, then:

```sh
sudo apt install ./el-modem-serial-dkms_1.0.0_all.deb
sudo usermod -aG dialout $USER      # then log out and in again
```

The package holds the driver's source. DKMS builds it for your kernel, and again whenever a new kernel is
installed; it loads at every start. The kernel's headers must be installed, which `apt` normally does:
if the installation says they are missing, run `sudo apt install linux-headers-$(uname -r)`.

### Fedora, AlmaLinux 9 and 10 and systems like them

Download `el-modem-serial-dkms-<version>-1.noarch.rpm` from the El-Modem release, then:

```sh
sudo dnf install epel-release       # not on Fedora: DKMS comes from there
sudo dnf install ./el-modem-serial-dkms-1.0.0-1.noarch.rpm
sudo usermod -aG dialout $USER      # then log out and in again
```

If the installation says the headers are missing, run `sudo dnf install kernel-devel-$(uname -r)`. If it says the
driver is built for a newer kernel, restart: a system update has already installed that kernel.

### Choose it in El-Modem

Now run `el-modem setup` and choose the port type `driver`. If the driver cannot be used yet, setup says why.
The dashboard shows the port's name, for example `/dev/ttyPipeA0`; that is what the terminal program opens.
Members of the group `dialout`, the usual group for serial ports, may use the ports.

### Secure Boot

With Secure Boot on, Linux loads only drivers signed with a key the computer knows. DKMS makes such a key for
this computer, and you approve it once:

1. Ubuntu asks for a password during the installation. On Debian, Fedora and AlmaLinux, run
   `sudo mokutil --import /var/lib/dkms/mok.pub` and choose one. You need it only once.
2. Restart. A blue screen appears for 10 seconds: press a key.
3. Choose **Enroll MOK**, **Continue**, **Yes**, type the password, and choose **Reboot**.

If you miss the blue screen, request it again with `sudo mokutil --import` and the key's file:
`/var/lib/shim-signed/mok/MOK.der` on Ubuntu, `/var/lib/dkms/mok.pub` on the others. The private key stays on this
computer, readable by root only. Whoever is root can sign other drivers with it, for this computer only.

### Remove

`sudo apt remove el-modem-serial-dkms` or `sudo dnf remove el-modem-serial-dkms`. The approved key stays; `sudo mokutil --delete` and the key's file
take it back.

## Other Linux systems

Build it by hand. This needs git, make, a compiler and the headers of the running kernel:

```sh
packaging/serial/build-driver.sh /absolute/new/serialsim-build
sudo insmod /absolute/new/serialsim-build/serialsim.ko nr_pipe_ports=0 nr_echo_ports=0 nr_dyn_pipe_ports=64
```

Sign the module if Secure Boot is on, and give `/dev/ttyPipe*` to a group with a udev rule like
[ours](deb/udev.rules), never to everyone. Build it again after each kernel update.

## What it is

[serialsim](https://github.com/cminyard/serialsim) by Corey Minyard, revision
`60c0f40d884d92b80442857ed1b659f60294d9fb`, GPL-2.0-or-later, with three patches under the same licence:

- `serialsim-flow.patch`: flow control stops the transfer, one program at a time may open a port, and El-Modem
  can ask whether a program has it open (ioctl `0x800454ec`).
- `serialsim-close.patch`: a port may close or disappear at any moment. Without it the computer could freeze when
  El-Modem ended while a terminal had the port open, and the modem did not notice a terminal closing while
  data was arriving. **If you built the driver by hand before 1.2.0, build it again.**
- `serialsim-order.patch`: a BREAK or a drop of DTR keeps its exact place among the data, and none is missed.
  After ioctl `0x54f1` El-Modem reads them among the data, as the bytes `ff 00` and a number, with a data byte `ff`
  doubled. The driver writes these marks itself, because some kernels (RHEL 9's) do not double `ff`; `0x54ee` and `0x54ef` discard what the program or
  El-Modem has written but the port has not sent, so that the rest of a file is not read as commands when a call
  ends; `0x54f0` sends a BREAK without waiting for a slow terminal.

`build-deb.sh /absolute/output-directory` and `build-rpm.sh /absolute/output-directory` make the packages. They need
git and `dpkg-deb` or `rpmbuild`, and give the same file for the same source and tools.

## Tested

The packages, with Secure Boot on, in virtual machines: Ubuntu 24.04 with kernels 6.8 and 7.0, Debian 13 with
kernel 6.12, AlmaLinux 9 (5.14) and 10 (6.12) and Fedora 45 (7.3), both with SELinux on. The driver also builds, untested, for the kernels of Debian 12 (6.1), Ubuntu 22.04 (5.15 and 6.8) and
Ubuntu 26.04 (7.0). To test another system, as a member of `dialout`:

```sh
EL_MODEM_TEST_DRIVER=1 PYTHONPATH=lab/asterisk python3 -m unittest test_modem_serial_driver -v
python3 packaging/serial/check_driver.py
python3 lab/asterisk/driver_e2e.py      # two modems call each other; needs pyserial and El-Modem's Python packages
```
