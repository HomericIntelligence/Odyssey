#!/usr/bin/env bash
# Let podman tear down its rootless network namespace on Ubuntu 26.04.
#
# Ubuntu 26.04 ships an AppArmor profile for `pasta` (podman's rootless network
# helper) that denies the SIGTERM podman sends when it cleans up the rootless
# netns. Container removal then fails with:
#
#   Error response from daemon: removing container <id> network: 1 error
#   occurred: * rootless netns: kill network process: permission denied
#
# which aborted `podman compose up` on Recreate in run 49008018997
# (LP #2154379, actions/runner-images#15182). The profile has no `local/`
# include, so the missing signal rule has to be added to the profile itself.
#
# This lives apart from ensure-podman-runtime.sh deliberately: that bootstrap's
# contract is user-space only (see tests/smoke/test_container_runtime_workflow_properties.py,
# which asserts it never uses sudo). Idempotent, and a no-op on images without
# the profile (24.04, macOS runners).

set -euo pipefail

pasta_profile="/etc/apparmor.d/usr.bin.pasta"
if [[ ! -f "$pasta_profile" ]]; then
    echo "No pasta AppArmor profile on this image; nothing to repair."
    exit 0
fi

if grep -q 'signal (receive).*peer=podman' "$pasta_profile"; then
    echo "pasta AppArmor profile already permits signals from podman."
else
    echo "Allowing podman to signal pasta in $pasta_profile"
    sudo cp -p "$pasta_profile" "${pasta_profile}.odyssey-orig"
    sudo sed -i '$ i\  signal (receive) set=(term) peer=podman,' "$pasta_profile"
    sudo apparmor_parser -r "$pasta_profile"
fi

# Load-bearing check: this exact command fails while the denial is active, so a
# green result proves the reload took effect, not merely that the file changed.
if ! podman unshare --rootless-netns true; then
    echo "ERROR: rootless netns teardown is still blocked (pasta AppArmor profile)" >&2
    echo "       See https://bugs.launchpad.net/bugs/2154379" >&2
    exit 1
fi
echo "rootless netns teardown verified"
