"""Non-blocking local audible notification; no speakers are assumed."""
import sys
import threading


def sound_alert():
    def play():
        try:
            if sys.platform == "win32":
                import winsound
                winsound.Beep(1100, 160)
                winsound.Beep(850, 160)
            else:
                print("\a", end="", flush=True)
        except (RuntimeError, OSError):
            pass  # Visual alert/log remains; operator must verify speaker output.
    threading.Thread(target=play, daemon=True).start()
