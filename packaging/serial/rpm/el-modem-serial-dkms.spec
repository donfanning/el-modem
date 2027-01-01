%global debug_package %{nil}
%global __os_install_post %{nil}
%global _binary_payload w9.xzdio

Name:           el-modem-serial-dkms
Version:        @VERSION@
Release:        1
Summary:        Virtual serial port driver for El-Modem
License:        GPL-2.0-or-later
URL:            https://github.com/donfanning/el-modem
BuildArch:      noarch
AutoReqProv:    no
Requires:       dkms >= 2.8
Requires:       kmod
Recommends:     kernel-devel-matched
Recommends:     mokutil

%description
Gives El-Modem a real Linux serial port with all its signals: DTR, RTS, DCD,
DSR, CTS, RI and BREAK. Terminal programs open it like a port with a modem
attached.

This is the serialsim kernel module by Corey Minyard, revision
@REVISION@, with El-Modem's changes.
DKMS builds it for your kernel, and again after each kernel update. Members of
the dialout group may use the ports.

%install
mkdir -p %{buildroot}
cp -a %{staged}/. %{buildroot}/

%files
%defattr(-,root,root)
/usr/src/el-modem-serial-%{version}
/usr/lib/udev/rules.d/60-el-modem-serial.rules
/usr/lib/modules-load.d/el-modem-serial.conf
/usr/lib/modprobe.d/el-modem-serial.conf
%doc /usr/share/doc/el-modem-serial-dkms

%post
name=el-modem-serial
version=@VERSION@
headers="dnf install kernel-devel-"

@READY@

# An older version, or this one installed again: its source is still there, and its %preun leaves DKMS alone.
for old in $(dkms status -m "$name" 2>/dev/null | sed -n "s#^$name[/,] *\([^,: ]*\).*#\1#p" | sort -u); do
    dkms remove -m "$name" -v "$old" --all >/dev/null 2>&1 || :
done
dkms add -m "$name" -v "$version" >/dev/null || :
for build in /lib/modules/*/build; do
    [ -e "$build/Makefile" ] || continue
    kernel=${build#/lib/modules/}; kernel=${kernel%%/build}
    dkms install -m "$name" -v "$version" -k "$kernel" || { [ "$kernel" != "$(uname -r)" ] || built=no; }
done
load_driver
exit 0

%preun
if [ "$1" = 0 ]; then
    modprobe -r serialsim 2>/dev/null || :      # in use: gone after the next restart
    dkms remove -m el-modem-serial -v @VERSION@ --all || :
    for link in /lib/modules/*/weak-updates/serialsim.ko*; do       # DKMS leaves these when two kernels had it
        [ -L "$link" ] && [ ! -e "$link" ] || continue
        rm -f "$link"
        kernel=${link#/lib/modules/}
        depmod "${kernel%%/*}" || :
    done
fi
exit 0

%postun
[ ! -d /run/systemd/system ] || udevadm control --reload || :
exit 0
