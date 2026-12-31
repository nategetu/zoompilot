#!/usr/bin/env python3
"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Reads US speed limit signs from the road camera and publishes them on customReserved11, for the
screen and the log only.

The networks and OpenCV are not part of this repo (the networks are AGPL-3.0): the process runs
only where they were put in READER_DIR by hand. It has idle priority on the small cores, and is in
selfdrived's optional processes, so neither its load nor its death reaches driving.
"""
import os
import sys
import time

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.params import Params
from openpilot.common.realtime import set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.sign_reader import READER_DIR, SERVICE
from openpilot.sunnypilot.sign_reader.hold import SignHold

PERIOD = 0.5     # s between looks
MIN_SPEED = 1.   # m/s; parked at a light there is nothing new to read


def load_reader():
  sys.path[:0] = [READER_DIR, os.path.join(READER_DIR, "cv")]
  import cv2
  cv2.setNumThreads(1)
  from sign_vision.model import VisionModelCore  # ty: ignore[import-not-found]
  return cv2, VisionModelCore(is_metric=False)


def to_bgr(cv2, buf) -> np.ndarray:
  h, w, stride = buf.height, buf.width, buf.stride
  data = np.asarray(buf.data)
  y = data[:h * stride].reshape(h, stride)[:, :w]
  uv = data[buf.uv_offset:buf.uv_offset + h // 2 * stride].reshape(h // 2, stride)[:, :w]
  return cv2.cvtColor(np.concatenate([y, uv]), cv2.COLOR_YUV2BGR_NV12)


def main():
  from msgq.visionipc import VisionIpcClient

  os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
  set_core_affinity([0, 1, 2, 3])
  if Params().get_bool("IsMetric"):
    cloudlog.warning("signreaderd: the networks read US signs, whatever the display unit")

  cv2, reader = load_reader()
  hold = SignHold()
  pm = messaging.PubMaster([SERVICE])
  sm = messaging.SubMaster(["carState", "deviceMotion"])
  client = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  while not client.connect(False):
    time.sleep(0.2)

  last = time.monotonic()
  while True:
    start = time.monotonic()
    sm.update(0)
    v_ego = sm["carState"].vEgo
    yaw = sm["deviceMotion"].angularVelocityDevice
    hold.move(start, min(start - last, 2.), v_ego, yaw.z if yaw.valid else 0.)
    last = start

    mph, confidence, frame_id = 0, 0., 0
    if v_ego > MIN_SPEED:
      buf = client.recv(200)
      if buf is not None:
        frame_id = client.frame_id
        found = reader.infer(to_bgr(cv2, buf))
        if found is not None:
          mph, confidence = int(found.speed_limit_mph), float(found.confidence)
      hold.read(start, mph, confidence)

    msg = messaging.new_message(SERVICE, valid=True)
    out = getattr(msg, SERVICE)
    out.shownMph = hold.mph
    out.readMph = mph
    out.readConfidence = confidence
    out.frameId = frame_id
    out.holdDistance = hold.dist
    out.executionTime = time.monotonic() - start
    pm.send(SERVICE, msg)
    time.sleep(max(0.05, PERIOD - (time.monotonic() - start)))


if __name__ == "__main__":
  main()
