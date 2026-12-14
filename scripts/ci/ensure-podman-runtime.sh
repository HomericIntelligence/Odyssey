#!/usr/bin/env bash
# Select the compatible crun shipped on affected GitHub-hosted runners.
#
# Ubuntu runner images can contain both a distribution crun in /usr/bin and a
# newer runner-provided crun in /usr/local/bin.  Podman's default ordering may
# select the incompatible distribution binary.  Override only that affected
# pairing in the current user's containers.conf; never modify runner binaries.

set -euo pipefail

echo "Runner image: ImageOS=${ImageOS:-unknown} ImageVersion=${ImageVersion:-unknown}"
podman --version

if [[ -x /usr/local/bin/crun ]]; then
  echo "/usr/local/bin/crun version:"
  /usr/local/bin/crun --version
else
  echo "/usr/local/bin/crun is unavailable"
fi

if [[ -x /usr/bin/crun ]]; then
  echo "/usr/bin/crun version:"
  /usr/bin/crun --version
else
  echo "/usr/bin/crun is unavailable"
fi

selected_runtime="$(
  podman info --format '{{.Host.OCIRuntime.Path}}'
)"
echo "Podman initially selected OCI runtime: ${selected_runtime:-unknown}"

preferred_runtime="/usr/local/bin/crun"
distribution_runtime="/usr/bin/crun"

if [[ "$selected_runtime" == "$distribution_runtime" && -x "$preferred_runtime" ]]; then
  config_root="${XDG_CONFIG_HOME:-$HOME/.config}"
  runtime_config_dir="$config_root/containers/containers.conf.d"
  runtime_config="$runtime_config_dir/99-odyssey-ci-runtime.conf"

  mkdir -p "$runtime_config_dir"
  {
    echo "[engine.runtimes]"
    echo 'crun = ["/usr/local/bin/crun", "/usr/bin/crun"]'
  } >"$runtime_config"
  echo "Configured rootless crun ordering in $runtime_config"
fi

verified_runtime="$(
  podman info --format '{{.Host.OCIRuntime.Path}}'
)"
echo "Podman selected OCI runtime after bootstrap: ${verified_runtime:-unknown}"

if [[ "$selected_runtime" == "$distribution_runtime" && -x "$preferred_runtime" && "$verified_runtime" != "$preferred_runtime" ]]; then
  echo "ERROR: Podman selected $verified_runtime instead of $preferred_runtime" >&2
  exit 1
fi

# Ubuntu 26.04 ships an AppArmor profile for `pasta` (podman's rootless network
# helper) that denies the SIGTERM podman sends when it tears down the rootless
# netns. Container removal then fails with:
#
#   Error response from daemon: removing container <id> network: 1 error
#   occurred: * rootless netns: kill network process: permission denied
#
# which broke `podman compose up` on Recreate in run 49008018997 (LP #2154379,
# actions/runner-images#15182). The profile has no `local/` include, so the
# rule has to go into the profile itself. Idempotent, and a no-op on images
# without that profile (e.g. 24.04, macOS runners).
pasta_profile="/etc/apparmor.d/usr.bin.pasta"
if [[ -f "$pasta_profile" ]]; then
  if grep -q 'signal (receive).*peer=podman' "$pasta_profile"; then
    echo "pasta AppArmor profile already permits signals from podman"
  else
    echo "Allowing podman to signal pasta in $pasta_profile"
    sudo cp -p "$pasta_profile" "${pasta_profile}.odyssey-orig"
    sudo sed -i '$ i\  signal (receive) set=(term) peer=podman,' "$pasta_profile"
    sudo apparmor_parser -r "$pasta_profile"
  fi

  # Load-bearing check: this exact command fails while the denial is active,
  # so a green result proves the reload took effect (not merely that the file
  # was edited).
  if ! podman unshare --rootless-netns true; then
    echo "ERROR: rootless netns teardown is still blocked (pasta AppArmor profile)" >&2
    echo "       See https://bugs.launchpad.net/bugs/2154379" >&2
    exit 1
  fi
  echo "rootless netns teardown verified"
fi
