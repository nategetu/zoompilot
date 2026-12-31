"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import ast
import inspect
import math
from pathlib import Path

import pytest

from openpilot.selfdrive.selfdrived import selfdrived
from openpilot.sunnypilot import sign_reader
from openpilot.sunnypilot.sign_reader.hold import HOLD_DIST, SignHold
from openpilot.system.manager.process_config import managed_processes

# readings of the networks on recorded drives, (s, mph, confidence) at 4 looks/s
NIGHT_NO_SPEED_SIGNS = [(20.2, 40, .64), (20.5, 40, .64), (21.2, 45, .92), (25.0, 55, .64), (25.5, 55, .64), (29.2, 70, .64), (47.2, 70, .64), (56.5, 70, .64)]
DAY_30_AFTER_FALSE_40 = [(8.5, 40, .82), (15.8, 30, .64)] + [(17. + i / 4, 30, .95) for i in range(6)]
DAY_55 = [(10. + i / 4, 55, .64) for i in range(6)] + [(11.5, 55, .74), (11.8, 55, .74)] + [(12. + i / 4, 55, .95) for i in range(6)]
DAY_25_FAR = [(52. + i / 4, 25, .64) for i in range(20)]


def shown(reads):
  hold, out = SignHold(), []
  for t, mph, conf in reads:
    if (v := hold.read(t, mph, conf)) and (not out or out[-1] != v):
      out.append(v)
  return out


def test_wrong_night_readings_never_show():
  assert shown(NIGHT_NO_SPEED_SIGNS) == []


@pytest.mark.parametrize("step", [1, 2, 4], ids=["4 looks/s", "2 looks/s", "1 look/s"])
@pytest.mark.parametrize("reads, mph", [(DAY_30_AFTER_FALSE_40[2:], 30), (DAY_55, 55)])
def test_day_signs_show_at_any_rate_and_phase(reads, mph, step):
  for phase in range(step):
    assert shown(reads[phase::step]) == [mph]


@pytest.mark.parametrize("step", [1, 2])
def test_unsure_far_sign_shows_after_repeats(step):
  assert shown(DAY_25_FAR[::step]) == [25]


def test_single_false_reading_before_a_sign_does_not_show():
  assert shown(DAY_30_AFTER_FALSE_40) == [30]


def test_new_sure_sign_replaces_the_old_at_once():
  hold = SignHold()
  assert hold.read(0., 30, .95) == 30
  assert hold.read(.5, 45, .95) == 45


def test_sign_is_dropped_by_distance_and_by_a_turn_but_not_a_stop():
  hold = SignHold()
  hold.read(0., 30, .95)
  for i in range(600):  # five minutes at a light
    hold.move(i / 2, .5, 0., 0.)
  assert hold.mph == 30
  for i in range(int(HOLD_DIST / 10) + 1):
    hold.move(300 + i / 2, .5, 20., 0.)
  assert hold.mph == 0
  hold.read(500., 45, .95)
  for i in range(8):  # a right turn in 4 s
    hold.move(500. + i / 2, .5, 5., -math.radians(90) / 4)
  assert hold.mph == 0


def test_long_bend_keeps_the_sign():
  hold = SignHold()
  hold.read(0., 55, .95)
  for i in range(80):  # 90 degrees over 40 s
    hold.move(i / 2, .5, 20., math.radians(90) / 40)
  assert hold.mph == 55


def test_bad_motion_values_are_ignored():
  hold = SignHold()
  hold.read(0., 30, .95)
  hold.move(0., .5, math.nan, math.nan)
  assert hold.mph == 30 and hold.dist == 0.


def test_absent_reader_is_not_started_and_its_death_never_disengages():
  assert not managed_processes[sign_reader.PROCESS].enabled  # no reader installed on a test machine
  assert f"'{sign_reader.PROCESS}'" in inspect.getsource(selfdrived.SelfdriveD.__init__)


def test_nothing_but_the_screen_reads_it():
  root = Path(sign_reader.__file__).parents[2]
  users = {p.relative_to(root).as_posix() for p in root.rglob("*.py") if not {"tests", "third_party"} & set(p.parts) and
           any(isinstance(n, ast.Constant) and n.value == sign_reader.SERVICE for n in ast.walk(ast.parse(p.read_bytes())))}
  assert users == {"cereal/services.py", "sunnypilot/sign_reader/__init__.py", "selfdrive/ui/sunnypilot/ui_state.py"}
