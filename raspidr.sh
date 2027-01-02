#!/usr/bin/env bash
# RaspiDR services on the Pi: the knob and the assistant (src/assistant.py) as systemd units.
# The knob is src/knob.py, or the Rust service bin/raspidr-knob (crates/knob) when .env says RASPIDR_KNOB=rust.
# With RASPIDR_WAKE=rust there is a third unit, the wake word service bin/raspidr-wake (crates/wake): it owns the
# microphone while the assistant waits, and the assistant doesn't compute the wake word itself.
# Runs on the Pi from the project directory (deploy.sh ships it with the code); uses sudo for systemctl.
#   ./raspidr.sh install     Python dependencies into .venv + journal settings + PulseAudio off + memory cgroup
#                            + the sound card unit's exit code
#                            + install, enable and start the units
#   ./raspidr.sh uninstall   stop, disable and remove the units, the journal settings and the PulseAudio mask
#                            (.venv, settings and cgroup_enable=memory stay)
#   ./raspidr.sh journal     only the journal settings: kept on disk, 1 month max, 64 MB max
#   ./raspidr.sh knob        only the knob: rewrite its unit for RASPIDR_KNOB and restart it (the assistant keeps
#                            running and reconnects by itself)
#   ./raspidr.sh wake        only the wake word: add or remove its unit for RASPIDR_WAKE and restart the assistant
#   ./raspidr.sh start | stop | restart | status
#   ./raspidr.sh logs [-f]   journal of the units (-f — follow)
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
USER_NAME="$(id -un)"
USER_ID="$(id -u)"
WAKE_UNIT=raspidr-wake
GUARD_UNIT=raspidr-wifi-guard            # runs once at boot; start/stop/restart leave it alone
UNIT_DIR=/etc/systemd/system
JOURNAL_CONF=/etc/systemd/journald.conf.d/raspidr.conf
SOUNDCARD_DROPIN=/etc/systemd/system/wm8960-soundcard.service.d
CMDLINE=/boot/firmware/cmdline.txt
PULSE_NOTE="$HOME/PULSEAUDIO_DISABLED.txt"

if [[ "$USER_ID" == 0 ]]; then
  echo "run as the regular user, not root: the services run as that user and sudo is called where needed" >&2
  exit 1
fi

impl_of() {  # RASPIDR_KNOB | RASPIDR_WAKE in .env: python (also when it isn't set) or rust
  local impl=python
  if [[ -f "$DIR/.env" ]]; then
    impl="$(sed -n "s/^$1=//p" "$DIR/.env" | tail -1 | tr -d "\"' ")"
  fi
  case "${impl:-python}" in
    python | rust) echo "${impl:-python}" ;;
    *) echo "$1 in .env must be python or rust, not '$impl'" >&2; exit 1 ;;
  esac
}

knob_impl() {  # python (src/knob.py, needs pigpiod) | rust (bin/raspidr-knob)
  impl_of RASPIDR_KNOB
}

# python (the assistant computes the wake word) | rust (bin/raspidr-wake does); a bad value stops the script here
WAKE="$(impl_of RASPIDR_WAKE)" || exit 1
# start order: the knob owns the ring and the encoder, the wake word service the microphone
if [[ "$WAKE" == rust ]]; then
  UNITS=(raspidr-knob "$WAKE_UNIT" raspidr-assistant)
else
  UNITS=(raspidr-knob raspidr-assistant)
fi

write_unit() {  # name, description, command (relative to the project), extra [Unit] lines, extra [Service] lines
  sudo tee "$UNIT_DIR/$1.service" >/dev/null <<EOF
[Unit]
Description=$2
$4

[Service]
Type=simple
User=$USER_NAME
WorkingDirectory=$DIR
ExecStart=$DIR/$3
Restart=always
RestartSec=3
TimeoutStopSec=10
$5

[Install]
WantedBy=multi-user.target
EOF
}

install_deps() {
  [[ -d "$DIR/.venv" ]] || python3 -m venv --system-site-packages "$DIR/.venv"
  "$DIR/.venv/bin/python" -m pip install -q -r "$DIR/requirements.txt"  # -m: the venv was moved, script shebangs are stale
  "$DIR/.venv/bin/python" -c 'import openwakeword.utils as u; u.download_models()' >/dev/null 2>&1
  echo "dependencies are up to date"
}

install_knob_unit() {
  local impl
  impl="$(knob_impl)" || exit 1  # a bad RASPIDR_KNOB stops here instead of quietly installing the Python knob
  if [[ "$impl" == rust ]]; then
    [[ -x "$DIR/bin/raspidr-knob" ]] || { echo "RASPIDR_KNOB=rust but there is no bin/raspidr-knob — deploy.sh builds and ships it" >&2; exit 1; }
    # under 1 MB, asleep until a pin, the socket or a timer wakes it; reads the pins through the kernel, so
    # pigpiod (≈5% of a core just sampling them) is not needed — stopped here, and started again by hand for
    # tools/hwtest.py: sudo systemctl start pigpiod
    write_unit raspidr-knob "RaspiDR knob: encoder, LED ring, volume, battery" bin/raspidr-knob \
      "After=wm8960-soundcard.service" "MemoryMax=32M"
    sudo systemctl disable --now pigpiod >/dev/null 2>&1 || true
    sudo systemctl reset-failed pigpiod >/dev/null 2>&1 || true  # it exits non-zero on SIGTERM
    echo "knob: bin/raspidr-knob (Rust); pigpiod stopped and disabled"
  else
    # knob: ~15 MB, +~20 MB with bleak for the Triki token
    write_unit raspidr-knob "RaspiDR knob: encoder, LED ring, volume, battery, Triki token" ".venv/bin/python -u src/knob.py" \
      "After=pigpiod.service wm8960-soundcard.service bluetooth.service
Wants=pigpiod.service" "MemoryMax=96M"
    sudo systemctl enable pigpiod >/dev/null 2>&1 || true
    echo "knob: src/knob.py (Python, with pigpiod)"
  fi
}

install_wake_unit() {
  if [[ "$WAKE" == rust ]]; then
    [[ -x "$DIR/bin/raspidr-wake" ]] || { echo "RASPIDR_WAKE=rust but there is no bin/raspidr-wake — deploy.sh builds and ships it" >&2; exit 1; }
    # about 16 MB while it listens, about one while the assistant holds a pause for a dialog. It takes
    # openWakeWord's two feature models from .venv (install_deps downloads them) and its settings from .env
    write_unit "$WAKE_UNIT" "RaspiDR wake word: microphone, gate on quiet, features, classifier" bin/raspidr-wake \
      "After=wm8960-soundcard.service" "MemoryMax=64M"
    echo "wake word: bin/raspidr-wake (Rust); the assistant waits without the microphone"
  else
    sudo systemctl disable --now "$WAKE_UNIT" >/dev/null 2>&1 || true
    sudo rm -f "$UNIT_DIR/$WAKE_UNIT.service"
    echo "wake word: computed by the assistant (Python)"
  fi
}

install_assistant_unit() {
  local wake=""
  [[ "$WAKE" == rust ]] && wake=" $WAKE_UNIT.service"
  # XDG_RUNTIME_DIR: the assistant stops the user's PulseAudio (it grabs the sound card) via systemctl --user
  write_unit raspidr-assistant "RaspiDR voice assistant" ".venv/bin/python -u src/assistant.py" \
    "After=network-online.target wm8960-soundcard.service raspidr-knob.service$wake
Wants=network-online.target raspidr-knob.service$wake" \
    "Environment=XDG_RUNTIME_DIR=/run/user/$USER_ID
MemoryMax=320M"
}

install_units() {
  # MemoryMax: past it the kernel reclaims/kills inside the unit instead of dragging the whole Pi into swap
  # (works only with the memory cgroup on — see enable_memory_cgroup)
  install_knob_unit
  install_wake_unit
  install_assistant_unit
  # root, once per boot: reload the Wi-Fi driver (or reboot) when the chip's firmware failed to load.
  # Type=simple so boot doesn't wait the minute or so it may take
  sudo tee "$UNIT_DIR/$GUARD_UNIT.service" >/dev/null <<EOF
[Unit]
Description=RaspiDR Wi-Fi guard: reload brcmfmac or reboot when wlan0 doesn't appear at boot

[Service]
Type=simple
ExecStart=$DIR/src/tools/wifi_guard.sh

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload
  sudo systemctl enable "${UNITS[@]/%/.service}" "$GUARD_UNIT.service" >/dev/null 2>&1
  echo "units installed and enabled: ${UNITS[*]} $GUARD_UNIT"
}

tolerate_soundcard_exit() {
  # the WM8960 driver's own unit ends with `alsactl restore` for all cards; the HDMI card has no saved state, so
  # it exits 99 after restoring ours and the unit shows as failed on every boot. Count that as the success it is.
  # Takes effect at the next boot: no restart here — the script puts the speaker back to its maximum
  systemctl cat wm8960-soundcard.service >/dev/null 2>&1 || return 0
  sudo mkdir -p "$SOUNDCARD_DROPIN"
  printf '%s\n' "[Service]" "SuccessExitStatus=99" | sudo tee "$SOUNDCARD_DROPIN/raspidr.conf" >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl reset-failed wm8960-soundcard.service >/dev/null 2>&1 || true
  echo "wm8960-soundcard: exit 99 (no saved state for the HDMI card) counts as success"
}

install_journal() {
  # system-wide: Raspberry Pi OS keeps the journal in RAM only (Storage=volatile), so it's gone after a reboot
  # or a hang + power cycle; this drop-in sorts after the rpi one and wins
  sudo mkdir -p "$(dirname "$JOURNAL_CONF")"
  printf '%s\n' "[Journal]" "Storage=persistent" "MaxRetentionSec=1month" "MaxFileSec=1week" "SystemMaxUse=64M" \
    | sudo tee "$JOURNAL_CONF" >/dev/null
  sudo systemctl restart systemd-journald
  sudo journalctl --flush  # move what's in RAM to /var/log/journal now (at boot systemd does it itself)
  echo "journal: on disk, 1 month / 64 MB max"
}

disable_pulseaudio() {
  # PulseAudio is socket-activated by every login and takes the card: the microphone then records pure zeros
  systemctl --user mask --now pulseaudio.socket pulseaudio.service >/dev/null 2>&1 || true
  cat >"$PULSE_NOTE" <<'NOTE'
PulseAudio is disabled (masked) for this user by RaspiDR (raspidr.sh install).

Why: it starts on every login (socket activation), grabs the WM8960 sound card, and the
assistant's microphone then records pure zeros — the wake word stops working.

Turn it back on:
    systemctl --user unmask pulseaudio.socket pulseaudio.service
    systemctl --user start pulseaudio.socket
(./raspidr.sh uninstall does the same and removes this file.)
NOTE
  echo "PulseAudio masked (note: $PULSE_NOTE)"
}

enable_memory_cgroup() {
  # the Raspberry Pi firmware adds cgroup_disable=memory; a later cgroup_enable=memory wins. Needs a reboot.
  if ! grep -qw "cgroup_enable=memory" "$CMDLINE"; then
    sudo cp "$CMDLINE" "$CMDLINE.bak"
    sudo sed -i '1 s/$/ cgroup_enable=memory/' "$CMDLINE"
    echo "memory cgroup enabled in $CMDLINE (backup: $CMDLINE.bak) — reboot for MemoryMax to take effect"
  elif ! grep -qw memory /sys/fs/cgroup/cgroup.controllers; then
    echo "memory cgroup is set in $CMDLINE but not active yet — reboot"
  fi
}

kill_copies() {  # pattern of the Python copies to stop; a hand-started raspidr-knob goes too
  # copies started by hand (nohup, with or without -u) would fight the units for the ring and the microphone.
  # SIGTERM, then wait until they are gone: knob.py takes up to 4 s to let go of the Triki token and removes the
  # socket last — a knob started before that would lose its socket file, and the assistant couldn't reconnect
  pkill -f "$1" || true
  pkill -x raspidr-knob || true  # -x: the exact process name, so not this shell and not ssh
  for _ in 1 2 3 4 5 6 7 8; do
    pgrep -f "$1" >/dev/null || pgrep -x raspidr-knob >/dev/null || break
    sleep 1
  done
}

stop_all() {
  # the wake word unit by name: it may be installed while .env already says python
  sudo systemctl stop "${UNITS[@]}" "$WAKE_UNIT" 2>/dev/null || true
  # [k]nob / [a]ssistant — so the pattern doesn't match a command line that contains it (ssh, this shell)
  kill_copies "python[0-9.]* (-u )?src/([k]nob|[a]ssistant)\.py"
  pkill -x raspidr-wake || true  # one started by hand would keep the socket
}

installed() {
  [[ -f "$UNIT_DIR/raspidr-assistant.service" ]] || { echo "not installed: ./raspidr.sh install" >&2; exit 1; }
}

status() {
  systemctl --no-pager --lines=0 status "${UNITS[@]}" || true
  echo
  ps -eo rss=,args= | awk '/python -u src\/(knob|assistant)\.py|bin\/raspidr-(knob|wake)/ && !/awk/ {printf "%5.1f MB  %s\n", $1 / 1024, $NF}'
}

case "${1:-}" in
  install)
    stop_all  # first: pip next to a running assistant is too much for 416 MB
    install_deps
    install_journal
    tolerate_soundcard_exit
    disable_pulseaudio
    enable_memory_cgroup
    install_units
    sudo systemctl start "${UNITS[@]}"
    status
    ;;
  uninstall)
    sudo systemctl disable --now "${UNITS[@]}" "$WAKE_UNIT" "$GUARD_UNIT" 2>/dev/null || true
    for u in "${UNITS[@]}" "$WAKE_UNIT" "$GUARD_UNIT"; do sudo rm -f "$UNIT_DIR/$u.service"; done
    sudo systemctl daemon-reload
    if [[ -f "$JOURNAL_CONF" ]]; then
      sudo rm -f "$JOURNAL_CONF"
      sudo systemctl restart systemd-journald
    fi
    sudo rm -f "$SOUNDCARD_DROPIN/raspidr.conf"
    sudo rmdir "$SOUNDCARD_DROPIN" 2>/dev/null || true
    sudo systemctl daemon-reload  # again: the one above ran while the drop-in was still there
    systemctl --user unmask pulseaudio.socket pulseaudio.service >/dev/null 2>&1 || true
    rm -f "$PULSE_NOTE"
    echo "units, journal settings and the PulseAudio mask removed (.venv, ~/.config/raspidr, the journal itself"
    echo "and cgroup_enable=memory in $CMDLINE stay)"
    ;;
  journal)
    install_journal
    ;;
  knob)
    installed
    sudo systemctl stop raspidr-knob  # first: the Python knob dies with an error when pigpiod goes away under it
    kill_copies "python[0-9.]* (-u )?src/[k]nob\.py"
    install_knob_unit
    sudo systemctl daemon-reload
    sudo systemctl start raspidr-knob
    status
    ;;
  wake)
    installed
    # the assistant reads RASPIDR_WAKE when it starts, and its unit names the wake word unit: both go together
    sudo systemctl stop raspidr-assistant "$WAKE_UNIT" 2>/dev/null || true
    # copies started by hand; not kill_copies — that one also takes the knob down, and the knob stays as it is
    pkill -f "python[0-9.]* (-u )?src/[a]ssistant\.py" || true
    pkill -x raspidr-wake || true
    sleep 1
    install_wake_unit
    install_assistant_unit
    sudo systemctl daemon-reload
    sudo systemctl enable "${UNITS[@]/%/.service}" >/dev/null 2>&1
    sudo systemctl start "${UNITS[@]}"
    status
    ;;
  start)
    installed
    sudo systemctl start "${UNITS[@]}"
    ;;
  stop)
    installed
    sudo systemctl stop "${UNITS[@]}"
    ;;
  restart)
    installed
    stop_all
    sudo systemctl start "${UNITS[@]}"
    ;;
  status)
    status
    ;;
  logs)
    shift
    journalctl --no-pager -n 40 -o short -u raspidr-knob -u "$WAKE_UNIT" -u raspidr-assistant "$@"
    ;;
  *)
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
