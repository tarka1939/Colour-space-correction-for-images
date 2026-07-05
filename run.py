#!/usr/bin/env python3
"""Convenience launcher: `python run.py` starts the desktop GUI without installing the
package first (as long as `pip install -r requirements.txt` has been run).
"""

import sys

from animal_vision.gui.app import main

if __name__ == "__main__":
    sys.exit(main())
