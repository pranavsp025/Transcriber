"""Top-bar icon: start/stop recording, open the page. Also runs the local server."""
import signal
import threading
import webbrowser

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("AyatanaAppIndicator3", "0.1")
from gi.repository import AyatanaAppIndicator3 as AI  # noqa: E402
from gi.repository import GLib, Gtk  # noqa: E402

import server  # noqa: E402

ICONS = {"idle": "audio-input-microphone-symbolic",
         "recording": "media-record-symbolic",
         "processing": "content-loading-symbolic"}
LABELS = {"idle": "", "recording": "● REC", "processing": "…"}


class Tray:
    def __init__(self):
        self.ind = AI.Indicator.new("transcriber", ICONS["idle"], AI.IndicatorCategory.APPLICATION_STATUS)
        self.ind.set_status(AI.IndicatorStatus.ACTIVE)
        self.ind.set_title("Transcriber")
        menu = Gtk.Menu()
        self.toggle = self._item(menu, "Start recording", self.on_toggle)
        self._item(menu, "Open transcripts", lambda *_: webbrowser.open(server.URL))
        menu.append(Gtk.SeparatorMenuItem())
        self._item(menu, "Quit", self.on_quit)
        menu.show_all()
        self.ind.set_menu(menu)
        server.rec.listeners.append(lambda s: GLib.idle_add(self.set_state, s))

    @staticmethod
    def _item(menu, label, fn):
        item = Gtk.MenuItem(label=label)
        item.connect("activate", fn)
        menu.append(item)
        return item

    def set_state(self, s):
        self.ind.set_icon_full(ICONS[s], s)
        self.ind.set_label(LABELS[s], "")
        self.toggle.set_label("Stop recording" if s == "recording" else "Start recording")
        self.toggle.set_sensitive(s != "processing")

    def on_toggle(self, *_):
        if server.rec.state == "recording":
            threading.Thread(target=server.rec.stop, daemon=True).start()
            return
        try:
            server.rec.start()
        except RuntimeError as e:
            print(f"[transcriber] {e}", flush=True)

    def on_quit(self, *_):
        def finish():
            server.rec.stop()
            server.rec.wait()
            GLib.idle_add(Gtk.main_quit)
        threading.Thread(target=finish, daemon=True).start()
        return False


if __name__ == "__main__":
    try:
        server.serve()
    except OSError:
        print(f"Port {server.PORT} is in use, so the Transcriber is probably already running: {server.URL}")
        webbrowser.open(server.URL)
        raise SystemExit
    tray = Tray()
    for sig in (signal.SIGINT, signal.SIGTERM):
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, sig, tray.on_quit)
    Gtk.main()
