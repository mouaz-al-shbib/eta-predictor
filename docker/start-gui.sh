#!/bin/sh
# Start a virtual screen, share it through noVNC, then run the application on it.
set -e
rm -f /tmp/.X0-lock
Xvfb :0 -screen 0 1280x800x24 -nolisten tcp &
until [ -S /tmp/.X11-unix/X0 ]; do sleep 0.1; done
openbox &
x11vnc -display :0 -localhost -forever -shared -nopw -quiet &
websockify --web /usr/share/novnc 6080 localhost:5900 &
exec eta-predictor gui
