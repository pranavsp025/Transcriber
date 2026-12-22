#!/usr/bin/env bash
# One-time setup on a new Ubuntu/Debian device.
#   ./install.sh               system packages + app launcher
#   ./install.sh --autostart   also start at login
set -e
DIR="$(dirname "$(readlink -f "$0")")"
sudo apt install -y python3-venv python3-gi gir1.2-gtk-3.0 gir1.2-ayatanaappindicator3-0.1 pipewire-bin
APPS="$HOME/.local/share/applications"
mkdir -p "$APPS"
cat > "$APPS/transcriber.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Transcriber
Comment=Record and transcribe calls locally
Exec="$DIR/run.sh"
Icon=audio-input-microphone
Terminal=false
EOF
if [ "${1:-}" = --autostart ]; then
  mkdir -p "$HOME/.config/autostart" && cp "$APPS/transcriber.desktop" "$HOME/.config/autostart/"
fi
echo "Done. Start it with $DIR/run.sh or from the app menu."
