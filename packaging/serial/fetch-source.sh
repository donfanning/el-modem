#!/bin/sh
# Fetch the pinned serialsim source into a new directory and apply El-Modem's patches.
set -eu
revision=60c0f40d884d92b80442857ed1b659f60294d9fb
patch_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
git clone -q https://github.com/cminyard/serialsim.git "$1"
git -C "$1" -c advice.detachedHead=false checkout -q --detach "$revision"
[ "$(git -C "$1" rev-parse HEAD)" = "$revision" ]
for name in serialsim-flow.patch serialsim-close.patch serialsim-order.patch; do git -C "$1" apply "$patch_dir/$name"; done
