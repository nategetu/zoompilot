"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Finishing the stops the driving model plans with no car ahead (a light, a stop line).

The model's last braking is so light that the engine's creep beats it: the stop only latches under 0.3 m/s,
and a car that levels off at 0.4 rolls on over the line. So at walking pace, with the model's plan at rest,
ask for the stop, and hold it until the model asks to go.

It only reads a stop the model itself plans: it makes none, and it stands down behind a close lead, which the
lead MPC and roll_in own.
"""
import math

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants

T_IDXS = np.asarray(ModelConstants.T_IDXS)

STOPPED_V = 0.5  # m/s, the plan is at rest
LEAD_T, LEAD_D = 2.0, 12.  # a lead nearer than LEAD_D + LEAD_T * v is not ours

LATCH_V = 1.2  # m/s, over where the creep can level the car off
LATCH_T = 1.0  # s: the plan is at rest by then
GO_ACCEL = 0.1  # m/s^2, drive_helpers.should_stop's own threshold


def planned_stop_time(model) -> float | None:
  """The time (s) at which the model's plan first comes to rest, or None."""
  v = np.asarray(model.velocity.x, dtype=float)
  if len(v) != len(T_IDXS) or not np.isfinite(v).all():
    return None
  at_rest = np.flatnonzero(v < STOPPED_V)
  return float(T_IDXS[at_rest[0]]) if len(at_rest) else None


class StopFinish:
  def __init__(self):
    self.latched = False

  def update(self, v_ego: float, lead, model, a_model: float, active: bool) -> bool:
    """Whether to ask for the stop. a_model: the model's own acceleration. active: engaged, with the driver
    on neither pedal."""
    close_lead = lead.present and lead.dRel < LEAD_D + LEAD_T * v_ego
    if not active or close_lead or not math.isfinite(a_model):
      self.latched = False
    elif self.latched:
      self.latched = a_model < GO_ACCEL
    else:
      stop_t = planned_stop_time(model)
      self.latched = v_ego < LATCH_V and a_model < 0. and stop_t is not None and stop_t <= LATCH_T
    return self.latched
