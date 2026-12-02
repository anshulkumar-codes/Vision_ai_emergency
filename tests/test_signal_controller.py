"""Unit and integration tests for the Green-Wave Signal Controller state machine."""

from __future__ import annotations

import cv2
import pytest

from app.controller import (
    GreenWaveSignalController,
    LightColor,
    SignalControllerConfig,
    SignalState,
)
from app.core.config import BASE_DIR
from app.density import ROIDensityEngine
from app.vision import ONNXVehicleDetector


class FakeClock:
    """Deterministic monotonic clock for state machine tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def _make_controller(clock: FakeClock | None = None) -> tuple[GreenWaveSignalController, FakeClock]:
    clk = clock or FakeClock()
    cfg = SignalControllerConfig(
        intersection_id="8th_and_Main",
        base_green_sec=30.0,
        yellow_sec=3.0,
        all_red_sec=2.0,
        density_extension_threshold=0.50,
        density_extension_sec=15.0,
        emergency_hold_min_sec=10.0,
        emergency_clear_grace_sec=3.0,
        emergency_cooldown_sec=5.0,
    )
    ctrl = GreenWaveSignalController(
        lane_ids=["ZoneA", "ZoneB"],
        config=cfg,
        clock=clk,
    )
    return ctrl, clk


def test_default_config_and_unknown_lane_guard() -> None:
    ctrl = GreenWaveSignalController()
    assert ctrl.lane_ids == ("8th_and_Main_ZoneA", "8th_and_Main_ZoneB")
    assert ctrl.state == SignalState.BASE_GREEN
    with pytest.raises(KeyError):
        ctrl.update(emergency_lane_id="nonexistent_lane")


def test_normal_cycle_rotation_without_density_extension() -> None:
    ctrl, clk = _make_controller()

    t0 = ctrl.update(lane_densities={"ZoneA": 0.20, "ZoneB": 0.10})
    assert t0.signal_state == SignalState.BASE_GREEN
    assert t0.lane_lights == {"ZoneA": LightColor.GREEN, "ZoneB": LightColor.RED}

    # Before 30s -> still BASE_GREEN on ZoneA
    clk.advance(29.0)
    t1 = ctrl.update(lane_densities={"ZoneA": 0.20, "ZoneB": 0.10})
    assert t1.signal_state == SignalState.BASE_GREEN
    assert t1.active_lane_id == "ZoneA"

    # At 30s -> transitions to YELLOW_TRANSITION targeting ZoneB
    clk.advance(1.0)
    t2 = ctrl.update(lane_densities={"ZoneA": 0.20, "ZoneB": 0.10})
    assert t2.signal_state == SignalState.YELLOW_TRANSITION
    assert t2.lane_lights == {"ZoneA": LightColor.YELLOW, "ZoneB": LightColor.RED}
    assert t2.target_lane_id == "ZoneB"

    # After 3s yellow -> ALL_RED_CLEARANCE
    clk.advance(3.0)
    t3 = ctrl.update(lane_densities={"ZoneA": 0.20, "ZoneB": 0.10})
    assert t3.signal_state == SignalState.ALL_RED_CLEARANCE
    assert t3.lane_lights == {"ZoneA": LightColor.RED, "ZoneB": LightColor.RED}

    # After 2s all-red -> ZoneB becomes BASE_GREEN
    clk.advance(2.0)
    t4 = ctrl.update(lane_densities={"ZoneA": 0.20, "ZoneB": 0.10})
    assert t4.signal_state == SignalState.BASE_GREEN
    assert t4.active_lane_id == "ZoneB"
    assert t4.lane_lights == {"ZoneA": LightColor.RED, "ZoneB": LightColor.GREEN}


def test_density_extension_applied_once_then_rotates() -> None:
    ctrl, clk = _make_controller()

    # High density on ZoneA (>= 0.50) triggers 15s DENSITY_EXTENSION at 30s
    clk.advance(30.0)
    t1 = ctrl.update(lane_densities={"ZoneA": 0.68, "ZoneB": 0.15})
    assert t1.signal_state == SignalState.DENSITY_EXTENSION
    assert t1.density_extension_applied is True
    assert t1.lane_lights["ZoneA"] == LightColor.GREEN

    # Still green 14s into extension
    clk.advance(14.0)
    t2 = ctrl.update(lane_densities={"ZoneA": 0.75, "ZoneB": 0.15})
    assert t2.signal_state == SignalState.DENSITY_EXTENSION

    # At +15s extension complete -> must transition to YELLOW_TRANSITION (not re-extend)
    clk.advance(1.0)
    t3 = ctrl.update(lane_densities={"ZoneA": 0.75, "ZoneB": 0.15})
    assert t3.signal_state == SignalState.YELLOW_TRANSITION
    assert t3.lane_lights["ZoneA"] == LightColor.YELLOW


def test_immediate_emergency_override_on_active_green_lane() -> None:
    ctrl, clk = _make_controller()
    clk.advance(5.0)

    t = ctrl.update(
        lane_densities={"ZoneA": 0.40, "ZoneB": 0.20},
        emergency_lane_id="ZoneA",
        emergency_vehicle_type="ambulance",
    )
    assert t.signal_state == SignalState.GREEN_WAVE_OVERRIDE
    assert t.emergency_active is True
    assert t.active_lane_id == "ZoneA"
    assert t.lane_lights == {"ZoneA": LightColor.GREEN, "ZoneB": LightColor.RED}
    assert t.decision_latency_ms < 100.0


def test_opposing_lane_emergency_uses_yellow_and_all_red_safety_transition() -> None:
    ctrl, clk = _make_controller()
    clk.advance(5.0)

    # ZoneA is GREEN; emergency arrives on RED ZoneB -> ZoneA must go YELLOW first
    t1 = ctrl.update(
        lane_densities={"ZoneA": 0.30, "ZoneB": 0.60},
        emergency_lane_id="ZoneB",
        emergency_vehicle_type="fire_truck",
    )
    assert t1.signal_state == SignalState.YELLOW_TRANSITION
    assert t1.emergency_pending is True
    assert t1.active_lane_id == "ZoneA"
    assert t1.target_lane_id == "ZoneB"
    assert t1.lane_lights == {"ZoneA": LightColor.YELLOW, "ZoneB": LightColor.RED}

    # Repeated emergency frames mid-yellow must NOT reset yellow timer
    clk.advance(2.0)
    t2 = ctrl.update(
        lane_densities={"ZoneA": 0.30, "ZoneB": 0.60},
        emergency_lane_id="ZoneB",
        emergency_vehicle_type="fire_truck",
    )
    assert t2.signal_state == SignalState.YELLOW_TRANSITION
    assert t2.phase_remaining_sec == pytest.approx(1.0)

    # At 3s yellow complete -> ALL_RED_CLEARANCE
    clk.advance(1.0)
    t3 = ctrl.update(
        lane_densities={"ZoneA": 0.30, "ZoneB": 0.60},
        emergency_lane_id="ZoneB",
        emergency_vehicle_type="fire_truck",
    )
    assert t3.signal_state == SignalState.ALL_RED_CLEARANCE
    assert t3.lane_lights == {"ZoneA": LightColor.RED, "ZoneB": LightColor.RED}

    # At +2s all-red complete -> ZoneB enters GREEN_WAVE_OVERRIDE
    clk.advance(2.0)
    t4 = ctrl.update(
        lane_densities={"ZoneA": 0.30, "ZoneB": 0.60},
        emergency_lane_id="ZoneB",
        emergency_vehicle_type="fire_truck",
    )
    assert t4.signal_state == SignalState.GREEN_WAVE_OVERRIDE
    assert t4.active_lane_id == "ZoneB"
    assert t4.emergency_active is True
    assert t4.lane_lights == {"ZoneA": LightColor.RED, "ZoneB": LightColor.GREEN}


def test_emergency_hold_grace_restore_and_cooldown_logic() -> None:
    ctrl, clk = _make_controller()

    # Preempt ZoneA for an emergency on ZoneB
    ctrl.update(emergency_lane_id="ZoneB", emergency_vehicle_type="ambulance")
    clk.advance(3.0)
    ctrl.update(emergency_lane_id="ZoneB", emergency_vehicle_type="ambulance")
    clk.advance(2.0)
    t_override = ctrl.update(emergency_lane_id="ZoneB", emergency_vehicle_type="ambulance")
    assert t_override.signal_state == SignalState.GREEN_WAVE_OVERRIDE
    assert t_override.active_lane_id == "ZoneB"

    # Emergency disappears at +4s: must still hold until emergency_hold_min_sec (10s)
    clk.advance(4.0)
    t_hold = ctrl.update(lane_densities={"ZoneA": 0.2, "ZoneB": 0.4})
    assert t_hold.signal_state == SignalState.GREEN_WAVE_OVERRIDE

    # At +9.9s (hold not yet 10s) -> still holding
    clk.advance(5.9)
    assert ctrl.update().signal_state == SignalState.GREEN_WAVE_OVERRIDE

    # At +10.0s (hold=10s >= 10s AND grace=10s >= 3s) -> clears, emits event, enters yellow to restore ZoneA
    clk.advance(0.1)
    t_clear = ctrl.update(lane_densities={"ZoneA": 0.2, "ZoneB": 0.4})
    assert t_clear.completed_event is not None
    payload = t_clear.completed_event.to_slm_payload()
    assert payload["intersection_id"] == "8th_and_Main"
    assert payload["roi_id"] == "ZoneB"
    assert payload["vehicle_type"] == "Ambulance"
    assert payload["status"] == "Cleared"
    assert t_clear.signal_state == SignalState.YELLOW_TRANSITION
    assert t_clear.target_lane_id == "ZoneA"
    assert t_clear.cooldown_active is True
    assert t_clear.cooldown_remaining_sec == pytest.approx(5.0)

    # Complete restore yellow (3s) + all-red (2s) -> back to ZoneA BASE_GREEN
    clk.advance(3.0)
    assert ctrl.update().signal_state == SignalState.ALL_RED_CLEARANCE
    clk.advance(2.0)
    t_restored = ctrl.update()
    assert t_restored.signal_state == SignalState.BASE_GREEN
    assert t_restored.active_lane_id == "ZoneA"
    assert t_restored.cooldown_active is False

    # Check same-lane cooldown anti-flicker: trigger ZoneA, clear after 10s, then re-send ZoneA within 5s
    ctrl.update(emergency_lane_id="ZoneA", emergency_vehicle_type="ambulance")
    clk.advance(10.0)
    t_a_clear = ctrl.update()
    assert t_a_clear.completed_event is not None
    assert t_a_clear.signal_state == SignalState.BASE_GREEN
    assert t_a_clear.cooldown_active is True

    # 2s later (within 5s cooldown), stray ZoneA detection is suppressed
    clk.advance(2.0)
    t_suppressed = ctrl.update(emergency_lane_id="ZoneA", emergency_vehicle_type="ambulance")
    assert t_suppressed.signal_state == SignalState.BASE_GREEN
    assert t_suppressed.cooldown_active is True

    # Opposing lane ZoneB CAN still preempt during ZoneA's cooldown for safety
    t_cross = ctrl.update(emergency_lane_id="ZoneB", emergency_vehicle_type="fire_truck")
    assert t_cross.signal_state == SignalState.YELLOW_TRANSITION
    assert t_cross.emergency_pending is True
    assert t_cross.target_lane_id == "ZoneB"


def test_telemetry_to_dict_serializable() -> None:
    ctrl, _ = _make_controller()
    telemetry = ctrl.update(lane_densities={"ZoneA": 0.1, "ZoneB": 0.2})
    as_dict = telemetry.to_dict()
    assert as_dict["signal_state"] == "BASE_GREEN"
    assert as_dict["lane_lights"] == {"ZoneA": "GREEN", "ZoneB": "RED"}
    assert as_dict["completed_event"] is None


def test_end_to_end_vision_density_to_signal_controller() -> None:
    sample_img = (
        BASE_DIR
        / "data"
        / "processed"
        / "images"
        / "test"
        / "emergency_dataset_000001_ambulance2-349-_jpg.rf.0871b480cc0de1834b6c3974a62dfee4.jpg"
    )
    if not sample_img.exists():
        pytest.skip("Sample test image not present in workspace.")

    frame = cv2.imread(str(sample_img))
    assert frame is not None

    detector = ONNXVehicleDetector(providers=["CPUExecutionProvider"])
    density_engine = ROIDensityEngine()
    controller = GreenWaveSignalController()

    detections, _ = detector.detect_frame(frame)
    lane_results = density_engine.evaluate_all_lanes(
        detections, frame.shape, intersection_id="8th_and_Main"
    )
    telemetry = controller.step_from_density_results(lane_results)

    assert telemetry.signal_state == SignalState.GREEN_WAVE_OVERRIDE
    assert telemetry.emergency_active is True
    assert telemetry.active_lane_id == "8th_and_Main_ZoneA"
    assert telemetry.lane_lights["8th_and_Main_ZoneA"] == LightColor.GREEN
    assert telemetry.lane_lights["8th_and_Main_ZoneB"] == LightColor.RED
    assert telemetry.decision_latency_ms < 100.0
