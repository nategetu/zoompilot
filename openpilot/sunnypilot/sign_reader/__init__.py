"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Speed limit signs read from the road camera, display only.
"""
import os

READER_DIR = "/data/signreader"
PROCESS = "signreaderd"
SERVICE = "customReserved11"


def reader_installed() -> bool:
  return os.path.isfile(os.path.join(READER_DIR, "sign_vision", "model.py"))
