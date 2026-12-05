#!/usr/bin/env bash
# One-time root setup of a robot PC for live sessions. Safe to run again.
#
#     sudo bash grind/live/setup_host.sh [user]
#
# - brings every CAN interface up at 1 Mbit/s whenever its adapter appears (systemd-networkd), so nothing
#   needs root afterwards and replugging an adapter needs no command
# - removes brltty, which claims CH340 USB-serial chips (the STAR leaders) and disconnects them
# - adds the user to dialout so the leaders' serial ports open without root
# - warns about devices sharing an unpowered USB hub, which dropped adapters on the first rig
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }
user="${1:-${SUDO_USER:-}}"

install -D -m 644 /dev/stdin /etc/systemd/network/80-can.network <<'EOF'
[Match]
Kind=can

[CAN]
BitRate=1000000
RestartSec=100ms
EOF
systemctl enable --now systemd-networkd >/dev/null
networkctl reload
for link in $(ip -o link show type can | awk -F': ' '{print $2}'); do networkctl reconfigure "$link"; done
echo "CAN: every interface comes up at 1 Mbit/s on plug"

if dpkg -s brltty >/dev/null 2>&1; then
    systemctl stop brltty-udev.service brltty.service 2>/dev/null || true
    systemctl mask brltty-udev.service >/dev/null 2>&1 || true
    apt-get remove -y brltty >/dev/null
    echo "brltty removed: replug the STAR leaders once"
fi

if [ -n "$user" ] && ! id -nG "$user" | grep -qw dialout; then
    usermod -aG dialout "$user"
    echo "$user added to dialout: log out and in once"
fi

# CAN adapters (1d50:606f) and STAR leaders (CH340, 1a86:7523) by parent hub
for dev in /sys/bus/usb/devices/*; do
    [ -f "$dev/idVendor" ] || continue
    id="$(cat "$dev/idVendor"):$(cat "$dev/idProduct")"
    name="$(basename "$dev")"
    if [[ "$id" =~ ^(1d50:606f|1a86:7523)$ && "$name" == *.* ]]; then echo "${name%.*}"; fi
done | sort | uniq -c | awk '$1 > 2 {print "warning: " $1 " robot devices share USB hub " $2 "; give CAN adapters and leaders their own ports or a powered hub"}'
