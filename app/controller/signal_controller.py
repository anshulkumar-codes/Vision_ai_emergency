"""Deterministic Green-Wave traffic signal controller state machine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import time
from typing import Callable, Mapping, Sequence

from app.core.config import DEFAULT_INTERSECTION_ID, DEFAULT_ROI_ID, load_app_config
from app.density.roi_engine import LaneDensityResult, load_roi_zones_config


class LightColor(str, Enum):
    """Physical traffic signal lamp color for a lane."""

    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"


class SignalState(str, Enum):
    """Controller operating mode."""

    BASE_GREEN = "BASE_GREEN"
    DENSITY_EXTENSION = "DENSITY_EXTENSION"
    YELLOW_TRANSITION = "YELLOW_TRANSITION"
    ALL_RED_CLEARANCE = "ALL_RED_CLEARANCE"
    GREEN_WAVE_OVERRIDE = "GREEN_WAVE_OVERRIDE"


@dataclass(frozen=True, slots=True)
class SignalControllerConfig:
    """Timing and threshold parameters for the signal state machine."""

    intersection_id: str = DEFAULT_INTERSECTION_ID
    base_green_sec: float = 30.0
    yellow_sec: float = 3.0
    all_red_sec: float = 2.0
    density_extension_threshold: float = 0.50
    density_extension_sec: float = 15.0
    emergency_hold_min_sec: float = 10.0
    emergency_clear_grace_sec: float = 3.0
    emergency_cooldown_sec: float = 5.0

    @classmethod
    def from_app_config(cls) -> SignalControllerConfig:
        """Load controller timing parameters from configs/app_config.yaml."""
        cfg = load_app_config()
        project_cfg = cfg.get("project", {})
        ctrl_cfg = cfg.get("signal_controller", {})
        return cls(
            intersection_id=str(project_cfg.get("intersection_id", DEFAULT_INTERSECTION_ID)),
            base_green_sec=float(ctrl_cfg.get("base_green_sec", 30.0)),
            yellow_sec=float(ctrl_cfg.get("yellow_sec", 3.0)),
            all_red_sec=float(ctrl_cfg.get("all_red_sec", 2.0)),
            density_extension_threshold=float(ctrl_cfg.get("density_extension_threshold", 0.50)),
            density_extension_sec=float(ctrl_cfg.get("density_extension_sec", 15.0)),
            emergency_hold_min_sec=float(ctrl_cfg.get("emergency_hold_min_sec", 10.0)),
            emergency_clear_grace_sec=float(ctrl_cfg.get("emergency_clear_grace_sec", 3.0)),
            emergency_cooldown_sec=float(ctrl_cfg.get("emergency_cooldown_sec", 5.0)),
        )


@dataclass(frozen=True, slots=True)
class EmergencyEventRecord:
    """Structured audit record emitted when an emergency Green-Wave override clears."""

    event: str
    intersection_id: str
    roi_id: str
    vehicle_type: str
    started_at_iso: str
    cleared_at_iso: str
    duration_sec: float
    time_saved_sec: float
    status: str = "Cleared"

    def to_slm_payload(self) -> dict[str, str | float]:
        """Format payload matching the local Ollama SLM telemetry contract."""
        return {
            "event": self.event,
            "intersection_id": self.intersection_id,
            "roi_id": self.roi_id,
            "vehicle_type": self.vehicle_type,
            "time_saved_sec": round(self.time_saved_sec, 1),
            "duration_sec": round(self.duration_sec, 2),
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class SignalTelemetry:
    """Snapshot of the signal controller state after processing one frame/tick."""

    timestamp: float
    intersection_id: str
    signal_state: SignalState
    active_lane_id: str
    target_lane_id: str
    lane_lights: dict[str, LightColor]
    phase_elapsed_sec: float
    phase_remaining_sec: float
    density_extension_applied: bool
    emergency_active: bool
    emergency_pending: bool
    emergency_vehicle_type: str | None
    decision_latency_ms: float
    cooldown_active: bool
    cooldown_remaining_sec: float
    completed_event: EmergencyEventRecord | None = None

    def to_dict(self) -> dict[str, object]:
        """Convert telemetry snapshot to a JSON-serializable dictionary."""
        data = asdict(self)
        data["signal_state"] = self.signal_state.value
        data["lane_lights"] = {k: v.value for k, v in self.lane_lights.items()}
        if self.completed_event is not None:
            data["completed_event"] = self.completed_event.to_slm_payload()
        return data


class GreenWaveSignalController:
    """Deterministic traffic signal state machine with density extension & emergency preemption."""

    def __init__(
        self,
        lane_ids: Sequence[str] | None = None,
        config: SignalControllerConfig | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or SignalControllerConfig.from_app_config()
        self._clock = clock or time.monotonic

        if lane_ids is not None:
            resolved_lanes = [str(lid) for lid in lane_ids]
        else:
            try:
                zones, _, _ = load_roi_zones_config()
                resolved_lanes = [
                    zid
                    for zid, z in zones.items()
                    if z.intersection_id == self.config.intersection_id
                ] or list(zones.keys())
            except FileNotFoundError:
                resolved_lanes = [DEFAULT_ROI_ID]

        if not resolved_lanes:
            raise ValueError("GreenWaveSignalController requires at least one lane_id.")

        self.lane_ids: tuple[str, ...] = tuple(dict.fromkeys(resolved_lanes))
        self._state: SignalState = SignalState.BASE_GREEN
        self._active_idx: int = 0
        self._target_idx: int = 0
        self._state_entered_at: float = self._clock()
        self._extension_used_in_phase: bool = False

        # Emergency override tracking
        self._emergency_pending: bool = False
        self._emergency_target_idx: int | None = None
        self._emergency_vehicle_type: str | None = None
        self._override_started_at: float | None = None
        self._last_emergency_seen_at: float | None = None
        self._preempted_idx: int | None = None
        self._restoring_preempted_lane: bool = False
        self._last_cleared_lane_idx: int | None = None
        self._cooldown_until: float = 0.0

        self.completed_events: list[EmergencyEventRecord] = []

    @property
    def state(self) -> SignalState:
        return self._state

    @property
    def active_lane_id(self) -> str:
        return self.lane_ids[self._active_idx]

    @property
    def target_lane_id(self) -> str:
        return self.lane_ids[self._target_idx]

    def _lane_index(self, lane_id: str) -> int:
        if lane_id not in self.lane_ids:
            raise KeyError(f"Unknown lane_id '{lane_id}'. Configured lanes: {self.lane_ids}")
        return self.lane_ids.index(lane_id)

    def _next_lane_index(self, idx: int) -> int:
        return (idx + 1) % len(self.lane_ids)

    def _enter_state(self, new_state: SignalState, now: float, active_idx: int | None = None) -> None:
        self._state = new_state
        self._state_entered_at = now
        if active_idx is not None:
            self._active_idx = active_idx

    def _build_lane_lights(self) -> dict[str, LightColor]:
        lights = {lid: LightColor.RED for lid in self.lane_ids}
        if self._state in (
            SignalState.BASE_GREEN,
            SignalState.DENSITY_EXTENSION,
            SignalState.GREEN_WAVE_OVERRIDE,
        ):
            lights[self.active_lane_id] = LightColor.GREEN
        elif self._state == SignalState.YELLOW_TRANSITION:
            lights[self.active_lane_id] = LightColor.YELLOW
        return lights

    def _estimate_time_saved(self, lane_density: float, preempted_other_lane: bool) -> float:
        """Estimate seconds saved compared to waiting through a full static cycle."""
        cycle_delay = self.config.base_green_sec + self.config.yellow_sec + self.config.all_red_sec
        base_saving = cycle_delay if preempted_other_lane else self.config.density_extension_sec
        queue_bonus = max(0.0, min(1.0, lane_density)) * self.config.density_extension_sec
        return round(base_saving + queue_bonus, 1)

    def _start_yellow_or_switch(self, now: float, target_idx: int, emergency_pending: bool) -> None:
        self._target_idx = target_idx
        self._emergency_pending = emergency_pending
        if self.config.yellow_sec > 0.0:
            self._enter_state(SignalState.YELLOW_TRANSITION, now)
        elif self.config.all_red_sec > 0.0:
            self._enter_state(SignalState.ALL_RED_CLEARANCE, now)
        else:
            next_state = (
                SignalState.GREEN_WAVE_OVERRIDE if emergency_pending else SignalState.BASE_GREEN
            )
            self._activate_target_lane(now, next_state)

    def _activate_target_lane(self, now: float, next_state: SignalState) -> None:
        self._extension_used_in_phase = False
        self._emergency_pending = False
        self._enter_state(next_state, now, active_idx=self._target_idx)
        if next_state == SignalState.GREEN_WAVE_OVERRIDE:
            self._override_started_at = now
            self._last_emergency_seen_at = now

    def _conclude_emergency(self, now: float, lane_density: float) -> EmergencyEventRecord:
        started_at = self._override_started_at if self._override_started_at is not None else now
        duration = max(0.0, now - started_at)
        preempted_other = (
            self._preempted_idx is not None and self._preempted_idx != self._active_idx
        )
        vehicle_label = (self._emergency_vehicle_type or "emergency_vehicle").replace("_", " ").title()
        now_utc = datetime.now(timezone.utc)
        started_utc = datetime.fromtimestamp(
            now_utc.timestamp() - duration, tz=timezone.utc
        )

        record = EmergencyEventRecord(
            event="Emergency Green Wave Triggered",
            intersection_id=self.config.intersection_id,
            roi_id=self.active_lane_id,
            vehicle_type=vehicle_label,
            started_at_iso=started_utc.isoformat(),
            cleared_at_iso=now_utc.isoformat(),
            duration_sec=round(duration, 2),
            time_saved_sec=self._estimate_time_saved(lane_density, preempted_other),
            status="Cleared",
        )
        self.completed_events.append(record)
        self._last_cleared_lane_idx = self._active_idx
        self._cooldown_until = now + self.config.emergency_cooldown_sec

        restore_idx = self._preempted_idx
        self._override_started_at = None
        self._last_emergency_seen_at = None
        self._emergency_target_idx = None
        self._emergency_vehicle_type = None
        self._preempted_idx = None

        if restore_idx is not None and restore_idx != self._active_idx and len(self.lane_ids) > 1:
            self._restoring_preempted_lane = True
            self._start_yellow_or_switch(now, target_idx=restore_idx, emergency_pending=False)
        else:
            self._restoring_preempted_lane = False
            self._target_idx = self._active_idx
            self._extension_used_in_phase = False
            self._enter_state(SignalState.BASE_GREEN, now)

        return record

    def _phase_duration(self) -> float:
        if self._state == SignalState.BASE_GREEN:
            return self.config.base_green_sec
        if self._state == SignalState.DENSITY_EXTENSION:
            return self.config.density_extension_sec
        if self._state == SignalState.YELLOW_TRANSITION:
            return self.config.yellow_sec
        if self._state == SignalState.ALL_RED_CLEARANCE:
            return self.config.all_red_sec
        return self.config.emergency_hold_min_sec

    def update(
        self,
        lane_densities: Mapping[str, float] | None = None,
        emergency_lane_id: str | None = None,
        emergency_vehicle_type: str | None = None,
        timestamp: float | None = None,
    ) -> SignalTelemetry:
        """Advance the deterministic signal state machine for the current frame."""
        perf_start = time.perf_counter()
        now = float(timestamp) if timestamp is not None else self._clock()
        densities = dict(lane_densities or {})
        completed_event: EmergencyEventRecord | None = None

        if emergency_lane_id is not None:
            emerg_idx = self._lane_index(emergency_lane_id)
            in_same_lane_cooldown = (
                now < self._cooldown_until and emerg_idx == self._last_cleared_lane_idx
            )
            if not in_same_lane_cooldown:
                self._emergency_target_idx = emerg_idx
                if emergency_vehicle_type:
                    self._emergency_vehicle_type = emergency_vehicle_type

                if self._state == SignalState.GREEN_WAVE_OVERRIDE and emerg_idx == self._active_idx:
                    self._last_emergency_seen_at = now
                elif (
                    self._state in (SignalState.BASE_GREEN, SignalState.DENSITY_EXTENSION)
                    and emerg_idx == self._active_idx
                ):
                    # Active lane already holds green: instant priority override.
                    self._preempted_idx = self._active_idx
                    self._target_idx = self._active_idx
                    self._emergency_pending = False
                    self._override_started_at = now
                    self._last_emergency_seen_at = now
                    self._enter_state(SignalState.GREEN_WAVE_OVERRIDE, now)
                elif (
                    self._state in (SignalState.BASE_GREEN, SignalState.DENSITY_EXTENSION)
                    and emerg_idx != self._active_idx
                ):
                    # Opposing lane is green: enforce yellow + all-red safety transition first.
                    self._preempted_idx = self._active_idx
                    self._start_yellow_or_switch(now, target_idx=emerg_idx, emergency_pending=True)
                elif self._state == SignalState.YELLOW_TRANSITION:
                    if not self._emergency_pending:
                        self._target_idx = emerg_idx
                        self._emergency_pending = True
                        if self._preempted_idx is None:
                            self._preempted_idx = self._active_idx
                elif self._state == SignalState.ALL_RED_CLEARANCE:
                    if emerg_idx == self._active_idx or self._target_idx == emerg_idx:
                        self._target_idx = emerg_idx
                        self._emergency_pending = True
                        if self._preempted_idx is None:
                            self._preempted_idx = self._active_idx

        # Advance timed transitions
        elapsed = max(0.0, now - self._state_entered_at)

        if self._state == SignalState.GREEN_WAVE_OVERRIDE:
            if emergency_lane_id == self.active_lane_id:
                self._last_emergency_seen_at = now
            else:
                hold_elapsed = now - (self._override_started_at or now)
                clear_elapsed = now - (self._last_emergency_seen_at or now)
                if (
                    hold_elapsed >= self.config.emergency_hold_min_sec
                    and clear_elapsed >= self.config.emergency_clear_grace_sec
                ):
                    active_density = float(densities.get(self.active_lane_id, 0.0))
                    completed_event = self._conclude_emergency(now, active_density)

        elif self._state == SignalState.YELLOW_TRANSITION:
            if elapsed >= self.config.yellow_sec:
                if self.config.all_red_sec > 0.0:
                    self._enter_state(SignalState.ALL_RED_CLEARANCE, now)
                else:
                    next_state = (
                        SignalState.GREEN_WAVE_OVERRIDE
                        if self._emergency_pending
                        else SignalState.BASE_GREEN
                    )
                    self._activate_target_lane(now, next_state)

        elif self._state == SignalState.ALL_RED_CLEARANCE:
            if elapsed >= self.config.all_red_sec:
                next_state = (
                    SignalState.GREEN_WAVE_OVERRIDE
                    if self._emergency_pending
                    else SignalState.BASE_GREEN
                )
                self._restoring_preempted_lane = False
                self._activate_target_lane(now, next_state)

        elif self._state == SignalState.BASE_GREEN:
            if elapsed >= self.config.base_green_sec:
                active_density = float(densities.get(self.active_lane_id, 0.0))
                if (
                    not self._extension_used_in_phase
                    and active_density >= self.config.density_extension_threshold
                    and self.config.density_extension_sec > 0.0
                ):
                    self._extension_used_in_phase = True
                    self._enter_state(SignalState.DENSITY_EXTENSION, now)
                elif len(self.lane_ids) > 1:
                    self._start_yellow_or_switch(
                        now,
                        target_idx=self._next_lane_index(self._active_idx),
                        emergency_pending=False,
                    )
                else:
                    # Single-lane deployment resets base cycle cleanly.
                    self._enter_state(SignalState.BASE_GREEN, now)

        elif self._state == SignalState.DENSITY_EXTENSION:
            if elapsed >= self.config.density_extension_sec:
                if len(self.lane_ids) > 1:
                    self._start_yellow_or_switch(
                        now,
                        target_idx=self._next_lane_index(self._active_idx),
                        emergency_pending=False,
                    )
                else:
                    self._extension_used_in_phase = False
                    self._enter_state(SignalState.BASE_GREEN, now)

        phase_elapsed = max(0.0, now - self._state_entered_at)
        phase_dur = self._phase_duration()
        phase_remaining = max(0.0, phase_dur - phase_elapsed)
        cooldown_remaining = max(0.0, self._cooldown_until - now)
        decision_latency_ms = (time.perf_counter() - perf_start) * 1000.0

        return SignalTelemetry(
            timestamp=now,
            intersection_id=self.config.intersection_id,
            signal_state=self._state,
            active_lane_id=self.active_lane_id,
            target_lane_id=self.target_lane_id,
            lane_lights=self._build_lane_lights(),
            phase_elapsed_sec=round(phase_elapsed, 3),
            phase_remaining_sec=round(phase_remaining, 3),
            density_extension_applied=self._extension_used_in_phase,
            emergency_active=self._state == SignalState.GREEN_WAVE_OVERRIDE,
            emergency_pending=self._emergency_pending,
            emergency_vehicle_type=self._emergency_vehicle_type,
            decision_latency_ms=round(decision_latency_ms, 4),
            cooldown_active=cooldown_remaining > 0.0,
            cooldown_remaining_sec=round(cooldown_remaining, 3),
            completed_event=completed_event,
        )

    def step_from_density_results(
        self,
        results: Mapping[str, LaneDensityResult],
        timestamp: float | None = None,
    ) -> SignalTelemetry:
        """Advance the controller directly from ROIDensityEngine.evaluate_all_lanes() output."""
        densities = {roi_id: res.density_score for roi_id, res in results.items()}
        emergency_lane_id: str | None = None
        emergency_vehicle_type: str | None = None

        # Prefer active lane if multiple lanes report emergencies simultaneously.
        ordered_ids = [self.active_lane_id] + [
            rid for rid in results.keys() if rid != self.active_lane_id
        ]
        for rid in ordered_ids:
            res = results.get(rid)
            if res is not None and res.emergency_detected:
                emergency_lane_id = rid
                emergency_vehicle_type = (
                    res.emergency_vehicle_types[0] if res.emergency_vehicle_types else "emergency_vehicle"
                )
                break

        return self.update(
            lane_densities=densities,
            emergency_lane_id=emergency_lane_id,
            emergency_vehicle_type=emergency_vehicle_type,
            timestamp=timestamp,
        )

    def step_from_lane_result(
        self,
        result: LaneDensityResult,
        timestamp: float | None = None,
    ) -> SignalTelemetry:
        """Advance the controller from a single-lane ROIDensityEngine result."""
        return self.step_from_density_results({result.roi_id: result}, timestamp=timestamp)
