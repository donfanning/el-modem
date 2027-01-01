# Part of both packages, see stage.sh: $name, $version and $headers, the command for the kernel headers, are set.
say() { echo "el-modem-serial: $*"; }

secure_boot() {
    for f in /sys/firmware/efi/efivars/SecureBoot-*; do
        [ -r "$f" ] && [ "$(od -An -t u1 -j 4 -N 1 "$f" | tr -d ' ')" = 1 ] && return 0
    done
    return 1
}

# The key DKMS signs with: Ubuntu's own, or the one DKMS made (Debian). With both there, the driver names its signer.
key_enrolled() {
    signer=$(modinfo -k "$kernel" -F signer serialsim 2>/dev/null) || signer=
    key=
    for file in /var/lib/shim-signed/mok/MOK.der /var/lib/dkms/mok.pub; do
        [ -e "$file" ] || continue
        : "${key:=$file}"
        if [ -n "$signer" ] && grep -qaF -e "$signer" "$file"; then key=$file; break; fi
    done
    : "${key:=/var/lib/dkms/mok.pub}"
    mokutil --test-key "$key" 2>/dev/null | grep -q 'is already enrolled'
}

explain() {
    newest=$( { ls /lib/modules; echo "$kernel"; } | sort -V | tail -1)
    if ! modinfo -k "$kernel" serialsim >/dev/null 2>&1 && modinfo -k "$newest" serialsim >/dev/null 2>&1; then
        kernel=$newest
        say "the driver is built for the newer kernel on this computer ($kernel), which normally starts with the next restart."
        newer=yes
    fi
    if ! modinfo -k "$kernel" serialsim >/dev/null 2>&1; then
        if [ ! -e "/lib/modules/$kernel/build" ]; then
            say "the driver is not built yet: the headers of the running kernel ($kernel) are missing."
            say "Run: sudo $headers$kernel"
        else
            say "the driver did not build for the running kernel ($kernel)."
            say "The reason is in /var/lib/dkms/$name/$version/build/make.log"
        fi
    elif secure_boot && ! key_enrolled; then
        say "the driver is installed. Secure Boot needs you to approve this computer's signing key once:"
        if mokutil --test-key "$key" 2>/dev/null | grep -q 'already in the enrollment request'; then
            say "  1. Restart the computer."
            say "  2. A blue screen appears for 10 seconds. Press a key, then choose Enroll MOK, Continue, Yes,"
            say "     type the password you have just chosen, and choose Reboot."
        else
            say "  1. sudo mokutil --import $key"
            say "     and choose a password. You need it once, in step 3."
            say "  2. Restart the computer."
            say "  3. A blue screen appears for 10 seconds. Press a key, then choose Enroll MOK, Continue, Yes,"
            say "     type that password, and choose Reboot. If you miss the screen, start again at step 1."
        fi
    elif [ "${newer:-no}" = yes ]; then
        say "Restart the computer to use it."
    else
        say "the driver is installed but did not load. The reason: sudo modprobe serialsim; sudo dmesg | tail"
    fi
    group_hint
}

group_hint() {
    say "To use it as yourself: sudo usermod -aG dialout \$USER, then log out and in again."
}

# Load the driver, or say what is missing. $built is "no" if it could not be built.
load_driver() {
    kernel=$(uname -r)
    if [ ! -d /run/systemd/system ]; then
        return 0    # an image build or a container: nothing to load here
    fi
    udevadm control --reload || true
    if [ -d /sys/module/serialsim ] && ! modprobe -r serialsim 2>/dev/null; then
        say "a modem or terminal is using the driver now loaded. Restart the computer to use the new one."
    elif [ "${built:-yes}" = yes ] && modprobe serialsim 2>/dev/null; then
        udevadm settle || true
        say "the driver is ready."
        group_hint
    else
        explain
    fi
}
