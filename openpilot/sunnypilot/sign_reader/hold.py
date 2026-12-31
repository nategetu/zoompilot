"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Turns single sign readings into the one number shown on screen. Display only: nothing here
reaches the planner.
"""
import math
from collections import deque

SURE_CONFIDENCE = 0.945   # one reading this good shows at once; wrong ones reached 0.92 in the test clips
REPEATS = 3               # otherwise this many equal readings of the approaching sign
REPEAT_WINDOW = 2.5       # s they have to fall within
HOLD_DIST = 1600.         # m a sign is shown for without being seen again
TURN_ANGLE = math.radians(60)  # heading change that means another road
TURN_WINDOW = 10.         # s it has to happen within, so a long bend does not count


class SignHold:
  def __init__(self):
    self.mph = 0
    self.dist = 0.
    self._reads: deque[tuple[float, int]] = deque()
    self._yaw: deque[tuple[float, float]] = deque()

  def clear(self) -> None:
    self.mph = 0
    self.dist = 0.
    self._reads.clear()

  def move(self, t: float, dt: float, v_ego: float, yaw_rate: float) -> None:
    if math.isfinite(v_ego):
      self.dist += max(0., v_ego) * dt
    self._yaw.append((t, yaw_rate * dt if math.isfinite(yaw_rate) else 0.))
    while t - self._yaw[0][0] > TURN_WINDOW:
      self._yaw.popleft()
    if abs(sum(y for _, y in self._yaw)) > TURN_ANGLE:
      self.clear()
      self._yaw.clear()
    elif self.mph and self.dist > HOLD_DIST:
      self.clear()

  def read(self, t: float, mph: int, confidence: float) -> int:
    if mph > 0:
      self._reads.append((t, mph))
    while self._reads and t - self._reads[0][0] > REPEAT_WINDOW:
      self._reads.popleft()
    if mph > 0 and (confidence >= SURE_CONFIDENCE or sum(m == mph for _, m in self._reads) >= REPEATS):
      if mph != self.mph:
        self._reads = deque(r for r in self._reads if r[1] == mph)
      self.mph = mph
      self.dist = 0.
    return self.mph
