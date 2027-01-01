# Shared by build-deb.sh and build-rpm.sh, which set $here and $work: the patched source and the files both packages
# install, in $work/root. Compiles nothing.
version=1.0.0           # of the driver, not of El-Modem: raise it when the driver or its package changes
umask 022
sh "$here/fetch-source.sh" "$work/src"
revision=$(git -C "$work/src" rev-parse HEAD)
SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-$(git -C "$work/src" log -1 --format=%ct)}; export SOURCE_DATE_EPOCH
root=$work/root; usr=$root/usr/src/el-modem-serial-$version; doc=$root/usr/share/doc/el-modem-serial-dkms
fill() {        # fill FILE: put in the version and so on, and ready.sh where it says so
    sed -e "/^@READY@$/{r $here/ready.sh" -e 'd;}' -e "s/@VERSION@/$version/g" -e "s/@REVISION@/$revision/g" \
        -e "s/@SIZE@/${size:-0}/g" "$here/$1"
}
mkdir -p "$usr/include/linux" "$doc/patches" "$root/usr/lib/udev/rules.d" "$root/usr/lib/modules-load.d" \
    "$root/usr/lib/modprobe.d"
cp "$work/src/serialsim.c" "$here/deb/Kbuild" "$usr/"
cp "$work/src/include/linux/serialsim.h" "$usr/include/linux/"
fill deb/dkms.conf > "$usr/dkms.conf"
cp "$here/deb/udev.rules" "$root/usr/lib/udev/rules.d/60-el-modem-serial.rules"
cp "$here/deb/modules-load.conf" "$root/usr/lib/modules-load.d/el-modem-serial.conf"
cp "$here/deb/modprobe.conf" "$root/usr/lib/modprobe.d/el-modem-serial.conf"
cp "$here/COPYING" "$here/README.md" "$doc/"
cp "$here"/*.patch "$doc/patches/"
clean_root() {  # the same modes and times on every computer
    find "$root" -type d -exec chmod 755 {} +
    find "$root" -type f -exec chmod 644 {} +
    [ ! -d "$root/DEBIAN" ] || chmod 755 "$root/DEBIAN/postinst" "$root/DEBIAN/prerm" "$root/DEBIAN/postrm"
    find "$root" -exec touch -h -d "@$SOURCE_DATE_EPOCH" {} +
}
