"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Quicker catch-up behind a lead on Aggressive.

The driving model matches a lead's speed and all but ignores the gap, so Set Speed Assist is what closes
one, on a pace measured from stock ACC. On Aggressive, well behind a lead the radar and the camera both
see, that pace doubles: the approach jerk is four times as large (the pace goes with its root) and the
candidate rises twice as fast. The lead MPC and the set speed stay in the floor's minimum, so the gap
followed at, the top speed and every braking response are unchanged.
"""
import math

import numpy as np

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import COMFORT_BRAKE, STOP_DISTANCE, get_T_FOLLOW

CATCH_UP_RISE_JERK = 0.4  # m/s^3, controller.RISE_JERK doubled; under stock ACC's 0.6 limit
CATCH_UP_APPROACH_X = 4.  # on the approach jerk

# m past the gap the lead MPC wants, closing speed counted: none near the gap, so it eases in as usual.
# Replayed closed loop on 16 logged minutes with a lead, these cut the time 8-60 m past the gap with
# room to speed up by 27% (17% at [5, 15] and [-0.3, 0]); the lead MPC on its own would cut it 56%
EXCESS_BP = [2., 7.]
A_LEAD_BP = [-0.6, -0.3]  # m/s^2, not for a lead that is braking
MIN_PROB = 0.5  # modelProb of the radar lead
RATE_UP, RATE_DOWN = 1., 2.  # 1/s, so a lead flickering in and out does not step the pace


def gap_excess(lead, v_ego: float, t_follow: float) -> float:
  """m to the lead beyond the lead MPC's desired distance."""
  closing = max(v_ego ** 2 - max(lead.vLead, 0.) ** 2, 0.) / (2. * COMFORT_BRAKE)
  return lead.dRel - (STOP_DISTANCE + t_follow * v_ego + closing)


class CatchUp:
  def __init__(self, dt: float):
    self.dt = dt
    self.x = 0.

  def update(self, lead, v_ego: float, t_follow: float | None, personality: int) -> float:
    """0..1. personality: the enum's raw value."""
    target = 0.
    if (personality == log.LongitudinalPersonality.aggressive and lead.present and lead.radar and lead.modelProb >= MIN_PROB and
        all(math.isfinite(x) for x in (lead.dRel, lead.vLead, lead.aLeadK, v_ego))):
      t = get_T_FOLLOW(log.LongitudinalPersonality.aggressive) if t_follow is None else t_follow
      target = float(min(np.interp(gap_excess(lead, v_ego, t), EXCESS_BP, [0., 1.]),
                         np.interp(lead.aLeadK, A_LEAD_BP, [0., 1.])))
    self.x = float(np.clip(target, self.x - RATE_DOWN * self.dt, self.x + RATE_UP * self.dt))
    return self.x
