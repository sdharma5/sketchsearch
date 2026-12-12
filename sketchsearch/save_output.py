"""Copy everything a module prints into a text file as well."""

# How it works
# Use at the start of main():
#     save_output(PROJECT + '/results/synthetic_types/some_check.txt')
# From then on every print goes to the screen and to the file, and so do error
# messages (a STOP from SystemExit, or a traceback). The file is written line by
# line, so a run that stops early still leaves what it printed up to the stop.

import atexit
import os
import sys


class _Both:
    # sends text to the screen and to the file
    def __init__(self, screen, file):
        self.screen = screen
        self.file = file

    def write(self, text):
        self.screen.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.screen.flush()
        self.file.flush()

    def __getattr__(self, name):
        # anything else (encoding, isatty, ...) comes from the screen
        return getattr(self.screen, name)


# from now on, print to the screen and to this file
def save_output(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file = open(path, 'w', encoding='utf-8', newline='\n')
    screen = sys.stdout
    errors = sys.stderr
    sys.stdout = _Both(screen, file)
    sys.stderr = _Both(errors, file)

    def close():
        sys.stdout = screen
        sys.stderr = errors
        file.close()
    atexit.register(close)
    return path
