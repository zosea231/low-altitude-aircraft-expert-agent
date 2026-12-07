from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowalt_qa.engineering_tools import (
    ELLIPTIC_DEFLECTION_CONST,
    G0,
    CompositeBeamInput,
    ControlRedundancyInput,
    MissionSizingInput,
    RegulatoryCheckInput,
    RotorAeroInput,
    ThermalBudgetInput,
    calc_composite_beam_margin,
    calc_evtol_mission_sizing,
    calc_isa_and_rotor_aerodynamics,
    calc_multirotor_control_redundancy,
    calc_propulsion_thermal_budget,
    check_uas_regulatory_classification,
    execute_engineering_tool,
)


def test_tool1_isa_sea_level_high_plateau_and_coaxial_coupling() -> None:
    # Sea level planar 4-rotor check
    sl = calc_isa_and_rotor_aerodynamics(
        RotorAeroInput(
            mtow_kg=100.0,
            altitude_m=0.0,
            delta_isa_c=0.0,
            num_rotors=4,
            rotor_radius_m=0.8,
            is_coaxial=False,
            rpm_hover=1800.0,
            chord_75_m=0.09,
            figure_of_merit=0.75,
            motor_eta=0.90,
            esc_eta=0.96,
            cruise_speed_mps=45.0,
            cruise_lift_to_drag=12.0,
            cruise_prop_eta=0.80,
        )
    )
    assert math.isclose(sl.air_density_kg_m3, 1.2250, rel_tol=1e-3)
    assert math.isclose(sl.total_rotor_area_m2, sl.projected_disk_area_m2, rel_tol=1e-9)
    assert sl.cruise_electric_power_kw is not None
    expected_cruise_kw = (100.0 * G0 * 45.0) / (1000.0 * 12.0 * 0.80 * 0.90 * 0.96)
    assert math.isclose(sl.cruise_electric_power_kw, expected_cruise_kw, rel_tol=1e-5)

    # Coaxial X8: projected disk area is half of 8*pi*R^2, and shaft power scales with kappa_coax / sqrt(8)
    coax = calc_isa_and_rotor_aerodynamics(
        RotorAeroInput(
            mtow_kg=100.0,
            altitude_m=3000.0,
            delta_isa_c=15.0,
            num_rotors=8,
            rotor_radius_m=0.8,
            is_coaxial=True,
            coaxial_interference_factor=1.24,
            rpm_hover=2100.0,
            chord_75_m=0.09,
            figure_of_merit=0.75,
        )
    )
    assert math.isclose(coax.projected_disk_area_m2, 0.5 * coax.total_rotor_area_m2, rel_tol=1e-9)
    w = 100.0 * G0
    # Verify exact algebraic identity with Leishman coaxial projected-disk formula: (kappa / sqrt(2)) * W^1.5 / sqrt(2*rho*A_proj)
    expected_ideal_kw = (1.24 / math.sqrt(2.0)) * (w ** 1.5) / math.sqrt(2.0 * coax.air_density_kg_m3 * coax.projected_disk_area_m2) / 1000.0
    assert math.isclose(coax.hover_ideal_power_kw, expected_ideal_kw, rel_tol=1e-5)

    # Odd rotor count on coaxial must be rejected
    with pytest.raises(ValidationError):
        RotorAeroInput(mtow_kg=50.0, num_rotors=5, is_coaxial=True, rotor_radius_m=0.5, rpm_hover=2000.0)


def test_tool2_mission_sizing_closure_c_rate_unit_and_headwind_guard() -> None:
    out = execute_engineering_tool(
        "calc_evtol_mission_sizing",
        {
            "mtow_kg": 2400.0,
            "payload_kg": 480.0,
            "non_battery_empty_fraction": 0.50,
            "hover_power_kw": 420.0,
            "cruise_power_kw": 135.0,
            "aux_power_kw": 4.0,
            "takeoff_hover_sec": 60.0,
            "landing_hover_sec": 60.0,
            "transition_sec": 40.0,
            "transition_power_factor": 0.85,
            "range_km": 150.0,
            "cruise_speed_kmh": 240.0,
            "headwind_speed_kmh": 30.0,
            "reserve_min": 20.0,
            "cell_specific_energy_wh_kg": 300.0,
            "pack_integration_factor": 0.78,
            "max_dod": 0.85,
            "eol_soh": 0.85,
        },
    )
    assert math.isclose(out["ground_speed_kmh"], 210.0, rel_tol=1e-6)
    assert out["peak_c_rate_with_unit"].endswith(" C")
    assert "C_peak =" in out["formatted_summary"] and " C。" in out["formatted_summary"]

    # Extreme guard RT-R3-P2-04: cruise_speed <= headwind_speed must fail validation
    with pytest.raises(ValidationError, match="逆风风速"):
        MissionSizingInput(
            mtow_kg=100.0,
            payload_kg=10.0,
            hover_power_kw=25.0,
            cruise_power_kw=8.0,
            range_km=50.0,
            cruise_speed=60.0,
            headwind_speed=60.0,
        )


def test_tool3_composite_elliptic_exact_integral_and_limit_vs_ultimate_separation() -> None:
    # Numerical quadrature verification of exact elliptic lift tip deflection constant 1/8 - 4/(45*pi)
    from scipy.integrate import quad

    num_c, _ = quad(lambda x: (4.0 / math.pi) * math.sqrt(max(0.0, 1.0 - x * x)) * (x * x * (3.0 - x) / 6.0), 0.0, 1.0)
    assert math.isclose(ELLIPTIC_DEFLECTION_CONST, num_c, rel_tol=1e-9)

    res = calc_composite_beam_margin(
        CompositeBeamInput(
            section_type="box_spar",
            load_mode="elliptic_half_wing",
            half_span_or_arm_length_m=6.0,
            reference_force_n=12000.0,
            limit_load_factor=3.8,
            safety_factor=1.5,
            box_width_m=0.18,
            box_height_m=0.22,
            cap_thickness_m=0.012,
            web_thickness_m=0.006,
            effective_modulus_gpa=125.0,
            ultimate_strength_mpa=950.0,
            ultimate_shear_mpa=110.0,
            knockdown_factor=1.45,
            material_density_kg_m3=1580.0,
        )
    )
    # Stiffness deflection uses limit load, ultimate deflection = safety_factor * limit deflection
    assert math.isclose(res.ultimate_tip_deflection_mm, 1.5 * res.limit_tip_deflection_mm, rel_tol=1e-5)
    assert res.passed_strength_and_stiffness is True
    assert res.beam_mass_est_kg > 0.0

    # Invalid geometry: 2 * wall_thickness >= outer_diameter
    with pytest.raises(ValidationError, match="几何非法"):
        CompositeBeamInput(
            section_type="circular_tube",
            load_mode="cantilever_tip_point",
            half_span_or_arm_length_m=0.6,
            reference_force_n=200.0,
            outer_diameter_m=0.030,
            wall_thickness_m=0.016,
        )


def test_tool4_dual_thermal_path_three_stage_pcm_and_high_ambient_guard() -> None:
    # Stage 1: pre-melt sensible (never deduct latent heat before T_melt!)
    s1 = calc_propulsion_thermal_budget(
        ThermalBudgetInput(
            target_subsystem="battery_pack",
            electric_input_power_kw=40.0,
            bus_voltage_v=400.0,
            pack_internal_resistance_mohm=20.0,
            entropy_coeff_mv_per_k=0.3,
            batt_thermal_mass_kg=20.0,
            batt_cp_j_kg_k=1000.0,
            pcm_mass_kg=2.0,
            pcm_melting_temp_c=45.0,
            pcm_latent_heat_kj_kg=200.0,
            hover_burst_sec=60.0,
            initial_temp_c=25.0,
            ambient_temp_c=25.0,
            batt_max_allowable_temp_c=55.0,
        )
    )
    assert s1.battery_thermal is not None
    assert s1.battery_thermal.pcm_phase_state == "pre_melt_sensible"
    expected_dt = (s1.battery_thermal.peak_heat_loss_w * 60.0) / (20.0 * 1000.0)
    assert math.isclose(s1.battery_thermal.temp_rise_k, expected_dt, rel_tol=1e-5)

    # Stage 2: melting plateau isothermal clamp at T_melt = 45.0 C
    s2 = calc_propulsion_thermal_budget(
        ThermalBudgetInput(
            target_subsystem="battery_pack",
            electric_input_power_kw=160.0,
            bus_voltage_v=400.0,
            pack_internal_resistance_mohm=25.0,
            entropy_coeff_mv_per_k=0.35,
            batt_thermal_mass_kg=10.0,
            batt_cp_j_kg_k=1000.0,
            pcm_mass_kg=1.5,
            pcm_melting_temp_c=45.0,
            pcm_latent_heat_kj_kg=200.0,
            hover_burst_sec=60.0,
            initial_temp_c=35.0,
            ambient_temp_c=30.0,
            batt_max_allowable_temp_c=55.0,
        )
    )
    assert s2.battery_thermal is not None
    assert s2.battery_thermal.pcm_phase_state == "melting_plateau"
    assert math.isclose(s2.battery_thermal.final_temp_c, 45.0, abs_tol=1e-6)

    # Stage 3: post-melt superheat + RT-R3-P2-04 guard when ambient_temp_c >= max_allowable_temp_c
    s3 = calc_propulsion_thermal_budget(
        ThermalBudgetInput(
            target_subsystem="both_separate",
            electric_input_power_kw=220.0,
            bus_voltage_v=400.0,
            pack_internal_resistance_mohm=30.0,
            batt_thermal_mass_kg=8.0,
            batt_cp_j_kg_k=1000.0,
            pcm_mass_kg=0.3,
            pcm_melting_temp_c=40.0,
            pcm_latent_heat_kj_kg=180.0,
            hover_burst_sec=150.0,
            initial_temp_c=35.0,
            ambient_temp_c=56.0,
            batt_max_allowable_temp_c=55.0,
        )
    )
    assert s3.battery_thermal is not None and s3.drive_thermal is not None
    assert s3.battery_thermal.pcm_phase_state == "post_melt_superheat"
    assert s3.battery_thermal.within_thermal_limit is False
    assert s3.battery_thermal.max_allowable_thermal_resistance_k_w == 0.0
    assert any("被动对流散热温差 <= 0 K" in w for w in s3.warnings)


def test_tool5_lp_torque_ball_distinguishes_alternating_hex_from_ppnnpn_and_octo() -> None:
    # 1. Standard alternating planar hex: TWR=1.5296 >= 1.15, BUT torque ball radius == 0.0 -> uncontrollable!
    hex_alt = calc_multirotor_control_redundancy(
        ControlRedundancyInput(
            airframe_layout="hex_pn_alternating",
            mtow_kg=12.0,
            max_thrust_per_rotor_n=45.0,
        )
    )
    assert math.isclose(hex_alt.oei_4dof_twr, 1.5296, abs_tol=5e-4)
    assert hex_alt.oei_norm_torque_ball_radius == 0.0
    assert hex_alt.static_4dof_controllable is False
    assert hex_alt.all_rotors_4dof_controllable_count == 0

    # 2. Non-alternating PNPPNN/PPNNPN hex: 4/6 rotors controllable (k=0..3), worst-case k in {4,5} uncontrollable
    hex_non_alt_k1 = calc_multirotor_control_redundancy(
        ControlRedundancyInput(
            airframe_layout="hex_ppnnpn_non_alt",
            mtow_kg=12.0,
            max_thrust_per_rotor_n=45.0,
            failed_rotor_index=1,
        )
    )
    assert hex_non_alt_k1.static_4dof_controllable is True
    assert hex_non_alt_k1.oei_norm_torque_ball_radius >= 0.22
    assert hex_non_alt_k1.all_rotors_4dof_controllable_count == 4

    hex_non_alt_worst = calc_multirotor_control_redundancy(
        ControlRedundancyInput(
            airframe_layout="hex_ppnnpn_non_alt",
            mtow_kg=12.0,
            max_thrust_per_rotor_n=45.0,
            failed_rotor_index=None,
        )
    )
    assert hex_non_alt_worst.static_4dof_controllable is False
    assert hex_non_alt_worst.evaluated_failed_index in {4, 5}

    # 3. Coaxial X8 & Octo-X: 8/8 all single-rotor failures 4-DOF controllable!
    octo = calc_multirotor_control_redundancy(
        ControlRedundancyInput(
            airframe_layout="coax_octo_x8",
            mtow_kg=16.0,
            max_thrust_per_rotor_n=45.0,
        )
    )
    assert octo.static_4dof_controllable is True
    assert octo.all_rotors_4dof_controllable_count == 8
    assert octo.oei_norm_torque_ball_radius >= 0.35

    # 4. Quad-X: 4-DOF uncontrollable, 3-DOF relaxed-yaw emergency landable
    quad = calc_multirotor_control_redundancy(
        ControlRedundancyInput(
            airframe_layout="quad_x",
            mtow_kg=4.0,
            max_thrust_per_rotor_n=25.0,
        )
    )
    assert quad.static_4dof_controllable is False
    assert quad.emergency_spinning_landable is True

    # 5. RT-R3-P2-04: Collinear cant_signs with non-zero cant_angle_deg must be rejected
    with pytest.raises(ValidationError, match="共线"):
        ControlRedundancyInput(
            airframe_layout="hex_pn_alternating",
            mtow_kg=12.0,
            max_thrust_per_rotor_n=45.0,
            cant_angle_deg=12.0,
            cant_signs=[+1, -1, +1, -1, +1, -1],
        )


def test_tool6_decree761_micro_mtow_trap_agricultural_exemption_and_contradiction() -> None:
    # 1. Contradiction: empty_weight > mtow
    bad = check_uas_regulatory_classification(
        RegulatoryCheckInput(empty_weight_kg=8.0, mtow_kg=6.5)
    )
    assert bad.valid_input is False
    assert "质量守恒" in bad.contradiction_error

    # 2. Micro trap: empty_weight=0.20 kg (<0.25) BUT mtow=1.20 kg (>=0.25) -> MUST be Light, NOT Micro!
    trap = check_uas_regulatory_classification(
        RegulatoryCheckInput(empty_weight_kg=0.20, mtow_kg=1.20, max_agl_m=40.0, max_speed_kmh=30.0)
    )
    assert trap.weight_category_code == "Light"
    assert trap.weight_category_zh == "轻型"

    # True Micro
    micro = check_uas_regulatory_classification(
        RegulatoryCheckInput(
            empty_weight_kg=0.18,
            mtow_kg=0.24,
            max_agl_m=45.0,
            max_speed_kmh=35.0,
            operation_mode="vlos_recreational",
        )
    )
    assert micro.weight_category_code == "Micro"
    assert micro.requires_caac_pilot_license is False
    assert micro.requires_airworthiness_cert is False

    # 3. Agricultural plant protection exemption (Art. 16 Para. 2): Medium 95 kg crop sprayer -> exempt from CAAC license, needs operator cert
    agri = check_uas_regulatory_classification(
        RegulatoryCheckInput(
            empty_weight_kg=42.0,
            mtow_kg=95.0,
            max_agl_m=15.0,
            max_speed_kmh=36.0,
            operation_mode="agricultural_plant_protection",
        )
    )
    assert agri.weight_category_code == "Medium"
    assert agri.requires_airworthiness_cert is True
    assert agri.requires_caac_pilot_license is False
    assert "操作证书" in agri.pilot_qualification_requirement
    assert "生产许可证(PC)" in agri.required_airworthiness_certificates
