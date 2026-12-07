from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import numpy as np
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator
from scipy.optimize import linprog


G0 = 9.80665
R_GAS = 287.05287
GAMMA_AIR = 1.4
ELLIPTIC_DEFLECTION_CONST = (1.0 / 8.0) - (4.0 / (45.0 * math.pi))  # 0.0967057912863645

_TOOL_SEQ_COUNTER = itertools.count(1)


def _next_tool_handle(prefix: str) -> str:
    seq = next(_TOOL_SEQ_COUNTER)
    return f"TOOL:{prefix}_{seq:03d}"


def reset_tool_sequence() -> None:
    global _TOOL_SEQ_COUNTER
    _TOOL_SEQ_COUNTER = itertools.count(1)


# ============================================================================
# Tool 1: ISA Atmosphere & Single/Coaxial Rotor Aerodynamics
# ============================================================================


class RotorAeroInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    mtow_kg: float = Field(gt=0.01, le=50000.0, description="最大起飞质量 MTOW (kg)")
    altitude_m: float = Field(default=0.0, ge=-500.0, le=20000.0, description="飞行海拔高度 (m)")
    delta_isa_c: float = Field(default=0.0, ge=-50.0, le=50.0, description="相对ISA标准大气温差 ΔT (°C/K)")
    num_rotors: int = Field(ge=1, le=36, description="旋翼总数 N_rotors（共轴构型须为偶数，如X8共轴八桨填8）")
    rotor_radius_m: float = Field(gt=0.02, le=15.0, description="单旋翼半径 R (m)")
    is_coaxial: bool = Field(default=False, description="是否为上下共轴双桨构型")
    coaxial_interference_factor: float = Field(
        default=1.22,
        ge=1.10,
        le=1.42,
        description="共轴上下旋翼诱导功率干扰因子 κ_coax (Leishman典型值1.22~1.28)",
    )
    rpm_hover: float = Field(gt=10.0, le=60000.0, description="悬停工作转速 (RPM)")
    chord_75_m: float = Field(default=0.08, gt=0.005, le=2.0, description="75%半径处桨叶弦长 c_0.75 (m)")
    figure_of_merit: float = Field(default=0.72, ge=0.35, le=0.88, description="单旋翼悬停品质因数 FM")
    motor_eta: float = Field(default=0.88, ge=0.40, le=0.98, description="电机效率 η_motor")
    esc_eta: float = Field(default=0.95, ge=0.50, le=0.995, description="电调效率 η_esc")
    avionics_power_kw: float = Field(default=0.0, ge=0.0, le=50.0, description="机载航电与任务载荷常驻电功率 P_avionics (kW)")
    cruise_speed_mps: float = Field(default=0.0, ge=0.0, le=180.0, description="前飞/巡航真空速 V_cruise (m/s)")
    cruise_lift_to_drag: float | None = Field(
        default=None,
        gt=1.0,
        le=45.0,
        description="固定翼/复合翼/倾转旋翼巡航升阻比 (L/D)_cruise",
    )
    cruise_prop_eta: float = Field(default=0.78, ge=0.40, le=0.92, description="巡航推进器效率 η_prop,cruise")

    @model_validator(mode="after")
    def _validate_coaxial(self) -> "RotorAeroInput":
        if self.is_coaxial and self.num_rotors % 2 != 0:
            raise ValueError("共轴双桨构型(is_coaxial=True)的旋翼总数 num_rotors 必须为偶数")
        return self


class RotorAeroOutput(BaseModel):
    tool_handle: str
    isa_temp_k: float
    ambient_temp_k: float
    ambient_temp_c: float
    pressure_pa: float
    air_density_kg_m3: float
    speed_of_sound_mps: float
    dynamic_viscosity_pa_s: float
    total_rotor_area_m2: float
    projected_disk_area_m2: float
    disk_loading_n_m2: float
    disk_loading_kg_m2: float
    hover_induced_vel_iso_mps: float
    hover_ideal_power_kw: float
    hover_shaft_power_kw: float
    hover_electric_power_kw: float
    cruise_electric_power_kw: float | None
    tip_speed_mps: float
    hover_tip_mach: float
    advancing_tip_mach: float
    reynolds_75: float
    warnings: list[str]


def calc_isa_and_rotor_aerodynamics(inp: RotorAeroInput | dict[str, Any]) -> RotorAeroOutput:
    cfg = inp if isinstance(inp, RotorAeroInput) else RotorAeroInput.model_validate(inp)
    h = cfg.altitude_m
    if h <= 11000.0:
        t_isa = 288.15 - 0.0065 * h
        pressure = 101325.0 * ((1.0 - 0.0065 * h / 288.15) ** 5.255876)
    else:
        t_isa = 216.65
        p_11 = 101325.0 * ((1.0 - 0.0065 * 11000.0 / 288.15) ** 5.255876)
        pressure = p_11 * math.exp(-G0 * (h - 11000.0) / (216.65 * R_GAS))

    t_actual = t_isa + cfg.delta_isa_c
    if t_actual <= 50.0:
        raise ValueError(f"计算绝对大气温度过低 ({t_actual:.2f} K)，请检查海拔与温差输入")

    rho = pressure / (R_GAS * t_actual)
    sound_speed = math.sqrt(GAMMA_AIR * R_GAS * t_actual)
    mu = 1.716e-5 * ((t_actual / 273.15) ** 1.5) * (383.55 / (t_actual + 110.4))

    weight_n = cfg.mtow_kg * G0
    a_single = math.pi * (cfg.rotor_radius_m ** 2)
    a_rotor_sum = cfg.num_rotors * a_single
    a_proj = (cfg.num_rotors / 2.0) * a_single if cfg.is_coaxial else a_rotor_sum

    dl_n_m2 = weight_n / a_proj
    dl_kg_m2 = cfg.mtow_kg / a_proj

    v_i_iso = math.sqrt(weight_n / (2.0 * rho * a_rotor_sum))
    p_ideal_iso_w = (weight_n ** 1.5) / math.sqrt(2.0 * rho * a_rotor_sum)
    kappa_eff = cfg.coaxial_interference_factor if cfg.is_coaxial else 1.0
    p_hover_ideal_kw = (kappa_eff * p_ideal_iso_w) / 1000.0
    p_hover_shaft_kw = p_hover_ideal_kw / cfg.figure_of_merit
    p_hover_elec_kw = (p_hover_shaft_kw / (cfg.motor_eta * cfg.esc_eta)) + cfg.avionics_power_kw

    p_cruise_elec_kw: float | None = None
    if cfg.cruise_lift_to_drag is not None and cfg.cruise_speed_mps > 0.0:
        p_cruise_elec_kw = (
            (weight_n * cfg.cruise_speed_mps)
            / (1000.0 * cfg.cruise_lift_to_drag * cfg.cruise_prop_eta * cfg.motor_eta * cfg.esc_eta)
            + cfg.avionics_power_kw
        )

    omega = (2.0 * math.pi * cfg.rpm_hover) / 60.0
    v_tip = omega * cfg.rotor_radius_m
    mach_hover = v_tip / sound_speed
    mach_adv = (v_tip + cfg.cruise_speed_mps) / sound_speed
    v_75 = math.sqrt(((0.75 * v_tip) ** 2) + (cfg.cruise_speed_mps ** 2))
    re_75 = (rho * v_75 * cfg.chord_75_m) / mu

    warnings: list[str] = []
    if mach_adv >= 0.78:
        warnings.append(f"前进桨叶叶尖马赫数达 {mach_adv:.3f} >= 0.78，触发压缩性激波阻力发散与强噪声红灯告警")
    elif mach_adv >= 0.65:
        warnings.append(f"叶尖马赫数 {mach_adv:.3f} 处于 0.65~0.78 区间，气动声学厚度与载荷噪声偏高")
    if re_75 < 1.0e5:
        warnings.append(f"75%半径剖面雷诺数 Re={re_75:.0f} < 1.0e5，存在低雷诺数层流分离泡与型阻骤增风险")
    if dl_n_m2 > 500.0:
        warnings.append(f"地面投影盘载荷 {dl_n_m2:.1f} N/m² > 500 N/m²，存在强下洗气流与起降场地吹袭风险")

    return RotorAeroOutput(
        tool_handle=_next_tool_handle("ROTOR_AERO"),
        isa_temp_k=round(t_isa, 8),
        ambient_temp_k=round(t_actual, 8),
        ambient_temp_c=round(t_actual - 273.15, 8),
        pressure_pa=round(pressure, 6),
        air_density_kg_m3=round(rho, 8),
        speed_of_sound_mps=round(sound_speed, 8),
        dynamic_viscosity_pa_s=mu,
        total_rotor_area_m2=round(a_rotor_sum, 8),
        projected_disk_area_m2=round(a_proj, 8),
        disk_loading_n_m2=round(dl_n_m2, 8),
        disk_loading_kg_m2=round(dl_kg_m2, 8),
        hover_induced_vel_iso_mps=round(v_i_iso, 8),
        hover_ideal_power_kw=round(p_hover_ideal_kw, 8),
        hover_shaft_power_kw=round(p_hover_shaft_kw, 8),
        hover_electric_power_kw=round(p_hover_elec_kw, 8),
        cruise_electric_power_kw=round(p_cruise_elec_kw, 8) if p_cruise_elec_kw is not None else None,
        tip_speed_mps=round(v_tip, 8),
        hover_tip_mach=round(mach_hover, 8),
        advancing_tip_mach=round(mach_adv, 8),
        reynolds_75=round(re_75, 4),
        warnings=warnings,
    )


# ============================================================================
# Tool 2: eVTOL / UAS Multi-Phase Mission Energy & Mass Closure Sizing
# ============================================================================


class MissionSizingInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    mtow_kg: float = Field(gt=0.1, le=50000.0, description="最大起飞质量 MTOW (kg)")
    payload_kg: float = Field(ge=0.0, le=20000.0, description="设计商载/有效载荷质量 m_payload (kg)")
    non_battery_empty_fraction: float = Field(
        default=0.52,
        gt=0.15,
        lt=0.92,
        description="除电池外空机质量分数 f_empty,non_batt (典型值 0.45~0.58)",
    )
    hover_power_kw: float = Field(gt=0.01, le=20000.0, description="悬停总输入电功率 P_hover (kW)")
    cruise_power_kw: float = Field(gt=0.005, le=20000.0, description="巡航总输入电功率 P_cruise (kW)")
    aux_power_kw: float = Field(default=0.0, ge=0.0, le=500.0, description="附加系统常驻电功率 P_aux (kW)")
    takeoff_hover_sec: float = Field(default=60.0, ge=0.0, le=3600.0, description="垂直起飞悬停时长 t_to (s)")
    landing_hover_sec: float = Field(default=60.0, ge=0.0, le=3600.0, description="垂直着陆悬停时长 t_land (s)")
    transition_sec: float = Field(default=30.0, ge=0.0, le=1800.0, description="倾转/转换过渡总时长 t_trans (s)")
    transition_power_factor: float = Field(
        default=0.85,
        ge=0.30,
        le=1.35,
        description="过渡段相对悬停功率系数 α_trans",
    )
    range_km: float = Field(gt=0.1, le=5000.0, description="设计巡航航程 R_range (km)")
    cruise_speed_kmh: float = Field(
        gt=5.0,
        le=650.0,
        validation_alias=AliasChoices("cruise_speed_kmh", "cruise_speed"),
        description="巡航真空速 V_cruise (km/h)",
    )
    headwind_speed_kmh: float = Field(
        default=0.0,
        ge=0.0,
        le=300.0,
        validation_alias=AliasChoices("headwind_speed_kmh", "headwind_speed"),
        description="航线逆风风速 V_headwind (km/h)",
    )
    reserve_min: float = Field(default=20.0, ge=0.0, le=180.0, description="适航备份巡航时长 t_res (min)")
    cell_specific_energy_wh_kg: float = Field(
        default=280.0,
        gt=50.0,
        le=1000.0,
        description="电芯级标称比能量 e_cell (Wh/kg)",
    )
    pack_integration_factor: float = Field(
        default=0.76,
        gt=0.40,
        le=0.95,
        description="电芯到电池包成组效率系数 κ_pack",
    )
    max_dod: float = Field(default=0.85, gt=0.30, le=1.0, description="最大可用放电深度 DoD_max")
    eol_soh: float = Field(default=0.85, gt=0.50, le=1.0, description="寿命末期健康度系数 SOH_EOL")

    @model_validator(mode="after")
    def _validate_mission_bounds(self) -> "MissionSizingInput":
        if self.cruise_speed_kmh <= self.headwind_speed_kmh:
            raise ValueError(
                f"巡航真空速 ({self.cruise_speed_kmh} km/h) 必须严格大于逆风风速 ({self.headwind_speed_kmh} km/h)，"
                "否则地速 <= 0 无法完成航线闭合"
            )
        if self.payload_kg >= self.mtow_kg:
            raise ValueError("商载质量 payload_kg 不可大于或等于最大起飞质量 mtow_kg")
        return self


class MissionSizingOutput(BaseModel):
    tool_handle: str
    ground_speed_kmh: float
    cruise_time_min: float
    total_mission_time_min: float
    hover_energy_kwh: float
    transition_energy_kwh: float
    cruise_and_reserve_energy_kwh: float
    aux_energy_kwh: float
    total_mission_energy_kwh: float
    nominal_pack_wh_kg: float
    usable_pack_wh_kg: float
    required_battery_mass_kg: float
    required_battery_fraction: float
    available_battery_mass_kg: float
    mass_closure_margin_kg: float
    peak_c_rate: float
    peak_c_rate_with_unit: str
    mass_budget_closed: bool
    warnings: list[str]


def calc_evtol_mission_sizing(inp: MissionSizingInput | dict[str, Any]) -> MissionSizingOutput:
    cfg = inp if isinstance(inp, MissionSizingInput) else MissionSizingInput.model_validate(inp)

    v_ground_kmh = cfg.cruise_speed_kmh - cfg.headwind_speed_kmh
    t_hover_h = (cfg.takeoff_hover_sec + cfg.landing_hover_sec) / 3600.0
    t_trans_h = cfg.transition_sec / 3600.0
    t_cruise_h = cfg.range_km / v_ground_kmh
    t_res_h = cfg.reserve_min / 60.0
    t_all_h = t_hover_h + t_trans_h + t_cruise_h + t_res_h

    e_hover = cfg.hover_power_kw * t_hover_h
    e_trans = (cfg.transition_power_factor * cfg.hover_power_kw) * t_trans_h
    e_cruise_res = cfg.cruise_power_kw * (t_cruise_h + t_res_h)
    e_aux = cfg.aux_power_kw * t_all_h
    e_total = e_hover + e_trans + e_cruise_res + e_aux

    nominal_pack_wh_kg = cfg.cell_specific_energy_wh_kg * cfg.pack_integration_factor
    usable_pack_wh_kg = nominal_pack_wh_kg * cfg.max_dod * cfg.eol_soh

    m_batt_req = (1000.0 * e_total) / usable_pack_wh_kg
    f_batt_req = m_batt_req / cfg.mtow_kg
    m_batt_avail = cfg.mtow_kg * (1.0 - cfg.non_battery_empty_fraction) - cfg.payload_kg
    closure_margin = m_batt_avail - m_batt_req

    c_peak = (1000.0 * cfg.hover_power_kw) / (m_batt_req * nominal_pack_wh_kg)
    closed = closure_margin >= 0.0

    warnings: list[str] = []
    if not closed:
        warnings.append(
            f"质量预算未闭合：所需电池质量 {m_batt_req:.2f} kg 超出可用电池质量配额 {m_batt_avail:.2f} kg "
            f"(缺口 {abs(closure_margin):.2f} kg)"
        )
    if c_peak > 4.0:
        warnings.append(f"悬停峰值放电倍率达 {c_peak:.2f} C > 4.0 C，需校核高倍率电压跌落与脉冲温升")
    if cfg.reserve_min < 15.0:
        warnings.append(f"备份续航时间仅 {cfg.reserve_min:.1f} min，低于城市空中交通典型 15~30 min 适航裕度建议")

    return MissionSizingOutput(
        tool_handle=_next_tool_handle("MISSION_SIZING"),
        ground_speed_kmh=round(v_ground_kmh, 8),
        cruise_time_min=round(t_cruise_h * 60.0, 8),
        total_mission_time_min=round(t_all_h * 60.0, 8),
        hover_energy_kwh=round(e_hover, 8),
        transition_energy_kwh=round(e_trans, 8),
        cruise_and_reserve_energy_kwh=round(e_cruise_res, 8),
        aux_energy_kwh=round(e_aux, 8),
        total_mission_energy_kwh=round(e_total, 8),
        nominal_pack_wh_kg=round(nominal_pack_wh_kg, 8),
        usable_pack_wh_kg=round(usable_pack_wh_kg, 8),
        required_battery_mass_kg=round(m_batt_req, 8),
        required_battery_fraction=round(f_batt_req, 8),
        available_battery_mass_kg=round(m_batt_avail, 8),
        mass_closure_margin_kg=round(closure_margin, 8),
        peak_c_rate=round(c_peak, 8),
        peak_c_rate_with_unit=f"{c_peak:.2f} C",
        mass_budget_closed=closed,
        warnings=warnings,
    )


# ============================================================================
# Tool 3: Composite Circular Tube / Box Spar Stiffness & Strength Margin
# ============================================================================


class CompositeBeamInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    section_type: Literal["circular_tube", "box_spar"]
    load_mode: Literal["elliptic_half_wing", "cantilever_tip_point"]
    half_span_or_arm_length_m: float = Field(gt=0.05, le=30.0, description="半翼展或机臂悬臂长 L (m)")
    reference_force_n: float = Field(gt=0.1, description="1g基准单侧升力或单臂最大推力 F_ref (N)")
    limit_load_factor: float = Field(default=3.8, ge=1.0, le=12.0, description="设计限制载荷因子 n_limit")
    safety_factor: float = Field(default=1.5, ge=1.0, le=3.0, description="适航安全系数 f_s (CCAR常规1.5，GB42590底线1.33)")
    outer_diameter_m: float | None = Field(default=None, gt=0.004)
    wall_thickness_m: float | None = Field(default=None, gt=0.0003)
    box_width_m: float | None = Field(default=None, gt=0.005)
    box_height_m: float | None = Field(default=None, gt=0.005)
    cap_thickness_m: float | None = Field(default=None, gt=0.0003)
    web_thickness_m: float | None = Field(default=None, gt=0.0003)
    effective_modulus_gpa: float = Field(default=115.0, gt=5.0, le=400.0)
    ultimate_strength_mpa: float = Field(default=900.0, gt=30.0, le=3500.0)
    ultimate_shear_mpa: float = Field(default=95.0, gt=10.0, le=500.0)
    knockdown_factor: float = Field(default=1.45, ge=1.0, le=3.0, description="湿热×BVID综合折减系数")
    material_density_kg_m3: float = Field(default=1580.0, gt=500.0, le=5000.0, description="复材密度 ρ_mat (kg/m³)")

    @model_validator(mode="after")
    def _validate_geometry(self) -> "CompositeBeamInput":
        if self.section_type == "circular_tube":
            if self.outer_diameter_m is None or self.wall_thickness_m is None:
                raise ValueError("circular_tube 需要提供 outer_diameter_m 与 wall_thickness_m")
            if 2.0 * self.wall_thickness_m >= self.outer_diameter_m:
                raise ValueError("几何非法：圆管双倍壁厚 2*t_wall >= 外径 D_out")
        else:
            if None in (self.box_width_m, self.box_height_m, self.cap_thickness_m, self.web_thickness_m):
                raise ValueError("box_spar 需要提供 box_width_m, box_height_m, cap_thickness_m, web_thickness_m")
            assert self.box_width_m is not None and self.box_height_m is not None
            assert self.cap_thickness_m is not None and self.web_thickness_m is not None
            if 2.0 * self.cap_thickness_m >= self.box_height_m or 2.0 * self.web_thickness_m >= self.box_width_m:
                raise ValueError("几何非法：盒梁缘条厚 2*t_cap >= h 或腹板厚 2*t_web >= b")
        return self


class CompositeBeamOutput(BaseModel):
    tool_handle: str
    limit_load_n: float
    ultimate_load_n: float
    root_ultimate_bending_moment_nm: float
    moment_of_inertia_m4: float
    cross_section_area_m2: float
    allowable_stress_mpa: float
    allowable_shear_mpa: float
    ultimate_bending_stress_mpa: float
    ultimate_shear_stress_mpa: float
    ultimate_microstrain: float
    limit_tip_deflection_mm: float
    ultimate_tip_deflection_mm: float
    limit_deflection_to_span_ratio: float
    margin_of_safety_bending: float
    margin_of_safety_shear: float
    beam_mass_est_kg: float
    passed_strength_and_stiffness: bool
    warnings: list[str]


def calc_composite_beam_margin(inp: CompositeBeamInput | dict[str, Any]) -> CompositeBeamOutput:
    cfg = inp if isinstance(inp, CompositeBeamInput) else CompositeBeamInput.model_validate(inp)
    span = cfg.half_span_or_arm_length_m
    f_limit = cfg.limit_load_factor * cfg.reference_force_n
    f_ult = cfg.safety_factor * f_limit

    if cfg.section_type == "circular_tube":
        assert cfg.outer_diameter_m is not None and cfg.wall_thickness_m is not None
        d_out = cfg.outer_diameter_m
        t_w = cfg.wall_thickness_m
        d_in = d_out - 2.0 * t_w
        inertia = (math.pi / 64.0) * ((d_out ** 4) - (d_in ** 4))
        area = (math.pi / 4.0) * ((d_out ** 2) - (d_in ** 2))
        c_max = d_out / 2.0
        first_moment_q = ((d_out ** 3) - (d_in ** 3)) / 12.0
        b_shear = 2.0 * t_w
    else:
        assert cfg.box_width_m is not None and cfg.box_height_m is not None
        assert cfg.cap_thickness_m is not None and cfg.web_thickness_m is not None
        b = cfg.box_width_m
        h = cfg.box_height_m
        t_cap = cfg.cap_thickness_m
        t_web = cfg.web_thickness_m
        b_in = b - 2.0 * t_web
        h_in = h - 2.0 * t_cap
        inertia = (b * (h ** 3) - b_in * (h_in ** 3)) / 12.0
        area = b * h - b_in * h_in
        c_max = h / 2.0
        first_moment_q = (b * (h ** 2) - b_in * (h_in ** 2)) / 8.0
        b_shear = 2.0 * t_web

    if cfg.load_mode == "elliptic_half_wing":
        m_root_ult = (4.0 / (3.0 * math.pi)) * f_ult * span
        c_defl = ELLIPTIC_DEFLECTION_CONST
    else:
        m_root_ult = f_ult * span
        c_defl = 1.0 / 3.0

    e_pa = cfg.effective_modulus_gpa * 1.0e9
    sigma_ult_pa = (m_root_ult * c_max) / inertia
    sigma_ult_mpa = sigma_ult_pa / 1.0e6
    tau_ult_pa = (f_ult * first_moment_q) / (inertia * b_shear)
    tau_ult_mpa = tau_ult_pa / 1.0e6
    microstrain_ult = (sigma_ult_pa / e_pa) * 1.0e6

    allow_sigma_mpa = cfg.ultimate_strength_mpa / cfg.knockdown_factor
    allow_tau_mpa = cfg.ultimate_shear_mpa / cfg.knockdown_factor

    ms_bend = (allow_sigma_mpa / sigma_ult_mpa) - 1.0
    ms_shear = (allow_tau_mpa / tau_ult_mpa) - 1.0

    delta_limit_m = (c_defl * f_limit * (span ** 3)) / (e_pa * inertia)
    delta_ult_m = (c_defl * f_ult * (span ** 3)) / (e_pa * inertia)
    defl_ratio = delta_limit_m / span
    beam_mass = cfg.material_density_kg_m3 * area * span

    passed = (ms_bend >= 0.0) and (ms_shear >= 0.0) and (defl_ratio <= 0.08)

    warnings: list[str] = []
    if ms_bend < 0.0:
        warnings.append(f"弯曲强度裕度不足：MS_bend = {ms_bend:.3f} < 0（极限弯曲应力 {sigma_ult_mpa:.1f} MPa > 许用 {allow_sigma_mpa:.1f} MPa）")
    if ms_shear < 0.0:
        warnings.append(f"腹板/管壁剪切裕度不足：MS_shear = {ms_shear:.3f} < 0（极限剪应力 {tau_ult_mpa:.1f} MPa > 许用 {allow_tau_mpa:.1f} MPa）")
    if defl_ratio > 0.08:
        warnings.append(f"限制载荷刚度超标：δ_limit/L = {defl_ratio:.4f} > 0.08（尖端弹性挠度 {delta_limit_m*1000.0:.1f} mm）")
    if microstrain_ult > 4500.0:
        warnings.append(f"极限应变达 {microstrain_ult:.0f} με > 4500 με，超出典型航空碳纤维 BVID 损伤容限应变门槛")

    return CompositeBeamOutput(
        tool_handle=_next_tool_handle("COMP_BEAM"),
        limit_load_n=round(f_limit, 8),
        ultimate_load_n=round(f_ult, 8),
        root_ultimate_bending_moment_nm=round(m_root_ult, 8),
        moment_of_inertia_m4=inertia,
        cross_section_area_m2=area,
        allowable_stress_mpa=round(allow_sigma_mpa, 8),
        allowable_shear_mpa=round(allow_tau_mpa, 8),
        ultimate_bending_stress_mpa=round(sigma_ult_mpa, 8),
        ultimate_shear_stress_mpa=round(tau_ult_mpa, 8),
        ultimate_microstrain=round(microstrain_ult, 6),
        limit_tip_deflection_mm=round(delta_limit_m * 1000.0, 8),
        ultimate_tip_deflection_mm=round(delta_ult_m * 1000.0, 8),
        limit_deflection_to_span_ratio=round(defl_ratio, 8),
        margin_of_safety_bending=round(ms_bend, 8),
        margin_of_safety_shear=round(ms_shear, 8),
        beam_mass_est_kg=round(beam_mass, 8),
        passed_strength_and_stiffness=passed,
        warnings=warnings,
    )


# ============================================================================
# Tool 4: Dual-Path Propulsion & 3-Stage PCM Thermal Budget
# ============================================================================


class ThermalBudgetInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    target_subsystem: Literal["battery_pack", "motor_esc", "both_separate"] = "both_separate"
    electric_input_power_kw: float = Field(gt=0.01, le=5000.0, description="母线总输入电功率 P_elec (kW)")
    continuous_power_kw: float | None = Field(default=None, gt=0.01, description="稳态持续工况电功率 (kW)，未填则默认取 0.6*P_elec")
    bus_voltage_v: float = Field(gt=3.0, le=1500.0, description="母线工作电压 V_bus (V)")
    pack_internal_resistance_mohm: float = Field(default=18.0, ge=0.1, le=2000.0, description="电池包总内阻 R_int (mΩ)")
    entropy_coeff_mv_per_k: float = Field(default=0.35, ge=0.0, le=5.0, description="可逆熵热系数 |dU_ocv/dT| (mV/K)")
    motor_eta: float = Field(default=0.88, gt=0.3, le=0.99)
    esc_eta: float = Field(default=0.95, gt=0.5, le=0.999)
    batt_thermal_mass_kg: float = Field(default=12.0, gt=0.05)
    batt_cp_j_kg_k: float = Field(default=1020.0, gt=200.0, le=3000.0)
    pcm_mass_kg: float = Field(default=0.0, ge=0.0, description="电池包耦合相变材料质量 m_pcm (kg)")
    pcm_melting_temp_c: float = Field(default=45.0, ge=15.0, le=90.0, description="PCM 相变熔点温度 T_melt (°C)")
    pcm_latent_heat_kj_kg: float = Field(default=185.0, ge=50.0, le=500.0, description="PCM 相变潜热 L_pcm (kJ/kg)")
    drive_thermal_mass_kg: float = Field(default=3.5, gt=0.02, description="电机+电调有效受热总质量 (kg)")
    drive_cp_j_kg_k: float = Field(default=460.0, gt=200.0, le=1500.0)
    hover_burst_sec: float = Field(default=90.0, gt=0.0, le=3600.0)
    initial_temp_c: float = Field(default=30.0, ge=-45.0, le=80.0)
    ambient_temp_c: float = Field(default=30.0, ge=-45.0, le=60.0)
    batt_max_allowable_temp_c: float = Field(default=55.0, gt=20.0, le=90.0)
    drive_max_allowable_temp_c: float = Field(default=110.0, gt=40.0, le=220.0)
    convective_h_w_m2k: float = Field(default=65.0, gt=1.0, le=5000.0)
    fin_efficiency: float = Field(default=0.82, gt=0.2, le=1.0)


class SubsystemThermalResult(BaseModel):
    peak_heat_loss_w: float
    continuous_heat_loss_w: float
    adiabatic_rate_k_per_s: float
    pcm_latent_capacity_j: float
    final_temp_c: float
    temp_rise_k: float
    pcm_phase_state: Literal["no_pcm", "pre_melt_sensible", "melting_plateau", "post_melt_superheat", "initially_melted"]
    max_allowable_thermal_resistance_k_w: float
    min_required_cooling_area_m2: float
    within_thermal_limit: bool
    adiabatic_approximation_invalid: bool = False


class ThermalBudgetOutput(BaseModel):
    tool_handle: str
    bus_current_a: float
    battery_thermal: SubsystemThermalResult | None
    drive_thermal: SubsystemThermalResult | None
    warnings: list[str]


def _eval_subsystem_thermal(
    *,
    name_zh: str,
    q_peak_w: float,
    q_cont_w: float,
    thermal_mass_kg: float,
    cp_j_kg_k: float,
    pcm_mass_kg: float,
    pcm_melt_c: float,
    pcm_latent_kj_kg: float,
    burst_sec: float,
    t0_c: float,
    t_amb_c: float,
    t_max_c: float,
    h_w_m2k: float,
    fin_eta: float,
    warnings: list[str],
) -> SubsystemThermalResult:
    c_th = thermal_mass_kg * cp_j_kg_k
    e_gen = q_peak_w * burst_sec
    adiab_rate = q_peak_w / c_th
    e_pcm = 1000.0 * pcm_mass_kg * pcm_latent_kj_kg

    if pcm_mass_kg <= 0.0:
        phase_state: Literal["no_pcm", "pre_melt_sensible", "melting_plateau", "post_melt_superheat", "initially_melted"] = "no_pcm"
        t_end = t0_c + (e_gen / c_th)
    elif t0_c >= pcm_melt_c:
        phase_state = "initially_melted"
        t_end = t0_c + (e_gen / c_th)
        warnings.append(f"{name_zh}初始温度 ({t0_c:.1f} °C) >= PCM熔点 ({pcm_melt_c:.1f} °C)，相变材料已提前熔化无潜热缓冲")
    else:
        e_to_melt = c_th * (pcm_melt_c - t0_c)
        if e_gen <= e_to_melt:
            phase_state = "pre_melt_sensible"
            t_end = t0_c + (e_gen / c_th)
        elif e_gen <= e_to_melt + e_pcm:
            phase_state = "melting_plateau"
            t_end = pcm_melt_c
        else:
            phase_state = "post_melt_superheat"
            t_end = pcm_melt_c + ((e_gen - e_to_melt - e_pcm) / c_th)

    temp_rise = t_end - t0_c
    adiabatic_invalid = temp_rise > 200.0
    if adiabatic_invalid:
        warnings.append(
            f"{name_zh}绝热温升达 {temp_rise:.1f} K（超过 200 °C），绝热假设已失效，必须依赖主动风冷/液冷散热热阻设计"
        )

    delta_cool = t_max_c - t_amb_c
    if delta_cool <= 0.0:
        r_th_max = 0.0
        a_req = 0.0
        within_limit = False
        warnings.append(
            f"{name_zh}环境温度 ({t_amb_c:.1f} °C) >= 最高许用温度 ({t_max_c:.1f} °C)，被动对流散热温差 <= 0 K，"
            "热阻分母非正，必须采用主动制冷系统或限制环境最高运行温度"
        )
    else:
        r_th_max = delta_cool / max(q_cont_w, 1e-6)
        a_req = q_cont_w / (fin_eta * h_w_m2k * delta_cool)
        within_limit = t_end <= t_max_c
        if not within_limit:
            warnings.append(
                f"{name_zh}脉冲末端温度达 {t_end:.2f} °C（温升 {temp_rise:.2f} K），超出最高许用上限 {t_max_c:.1f} °C"
            )

    return SubsystemThermalResult(
        peak_heat_loss_w=round(q_peak_w, 8),
        continuous_heat_loss_w=round(q_cont_w, 8),
        adiabatic_rate_k_per_s=round(adiab_rate, 8),
        pcm_latent_capacity_j=round(e_pcm, 6),
        final_temp_c=round(t_end, 8),
        temp_rise_k=round(temp_rise, 8),
        pcm_phase_state=phase_state,
        max_allowable_thermal_resistance_k_w=round(r_th_max, 8),
        min_required_cooling_area_m2=round(a_req, 8),
        within_thermal_limit=within_limit,
        adiabatic_approximation_invalid=adiabatic_invalid,
    )


def calc_propulsion_thermal_budget(inp: ThermalBudgetInput | dict[str, Any]) -> ThermalBudgetOutput:
    cfg = inp if isinstance(inp, ThermalBudgetInput) else ThermalBudgetInput.model_validate(inp)
    p_cont_kw = cfg.continuous_power_kw if cfg.continuous_power_kw is not None else 0.6 * cfg.electric_input_power_kw

    i_peak = (1000.0 * cfg.electric_input_power_kw) / cfg.bus_voltage_v
    i_cont = (1000.0 * p_cont_kw) / cfg.bus_voltage_v
    r_ohm = cfg.pack_internal_resistance_mohm * 1.0e-3
    dudt_v_per_k = cfg.entropy_coeff_mv_per_k * 1.0e-3
    t0_k = cfg.initial_temp_c + 273.15

    warnings: list[str] = []
    batt_res: SubsystemThermalResult | None = None
    drive_res: SubsystemThermalResult | None = None

    if cfg.target_subsystem in {"battery_pack", "both_separate"}:
        q_batt_peak = (i_peak ** 2) * r_ohm + i_peak * t0_k * dudt_v_per_k
        q_batt_cont = (i_cont ** 2) * r_ohm + i_cont * t0_k * dudt_v_per_k
        batt_res = _eval_subsystem_thermal(
            name_zh="电池包",
            q_peak_w=q_batt_peak,
            q_cont_w=q_batt_cont,
            thermal_mass_kg=cfg.batt_thermal_mass_kg,
            cp_j_kg_k=cfg.batt_cp_j_kg_k,
            pcm_mass_kg=cfg.pcm_mass_kg,
            pcm_melt_c=cfg.pcm_melting_temp_c,
            pcm_latent_kj_kg=cfg.pcm_latent_heat_kj_kg,
            burst_sec=cfg.hover_burst_sec,
            t0_c=cfg.initial_temp_c,
            t_amb_c=cfg.ambient_temp_c,
            t_max_c=cfg.batt_max_allowable_temp_c,
            h_w_m2k=cfg.convective_h_w_m2k,
            fin_eta=cfg.fin_efficiency,
            warnings=warnings,
        )

    if cfg.target_subsystem in {"motor_esc", "both_separate"}:
        loss_frac = 1.0 - (cfg.esc_eta * cfg.motor_eta)
        q_drive_peak = 1000.0 * cfg.electric_input_power_kw * loss_frac
        q_drive_cont = 1000.0 * p_cont_kw * loss_frac
        drive_res = _eval_subsystem_thermal(
            name_zh="电驱系统(ESC+电机)",
            q_peak_w=q_drive_peak,
            q_cont_w=q_drive_cont,
            thermal_mass_kg=cfg.drive_thermal_mass_kg,
            cp_j_kg_k=cfg.drive_cp_j_kg_k,
            pcm_mass_kg=0.0,
            pcm_melt_c=cfg.pcm_melting_temp_c,
            pcm_latent_kj_kg=cfg.pcm_latent_heat_kj_kg,
            burst_sec=cfg.hover_burst_sec,
            t0_c=cfg.initial_temp_c,
            t_amb_c=cfg.ambient_temp_c,
            t_max_c=cfg.drive_max_allowable_temp_c,
            h_w_m2k=cfg.convective_h_w_m2k,
            fin_eta=cfg.fin_efficiency,
            warnings=warnings,
        )

    return ThermalBudgetOutput(
        tool_handle=_next_tool_handle("THERMAL_BUDGET"),
        bus_current_a=round(i_peak, 3),
        battery_thermal=batt_res,
        drive_thermal=drive_res,
        warnings=warnings,
    )


# ============================================================================
# Tool 5: Multirotor OEI Control Redundancy (LP-1 + LP-2 6-Direction Torque Ball)
# ============================================================================

_LAYOUT_SPECS: dict[str, tuple[list[float], list[int], list[int]]] = {
    # layout: (angles_deg, reaction_torque_spins, default_non_collinear_cant_signs)
    "quad_x": (
        [45.0, 135.0, 225.0, 315.0],
        [+1, -1, +1, -1],
        [+1, +1, -1, -1],
    ),
    "hex_pn_alternating": (
        [0.0, 60.0, 120.0, 180.0, 240.0, 300.0],
        [+1, -1, +1, -1, +1, -1],
        [+1, +1, -1, -1, +1, -1],
    ),
    "hex_ppnnpn_non_alt": (
        [0.0, 60.0, 120.0, 180.0, 240.0, 300.0],
        [+1, +1, -1, -1, +1, -1],
        [+1, -1, +1, -1, +1, -1],
    ),
    "octo_x": (
        [22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5],
        [+1, -1, +1, -1, +1, -1, +1, -1],
        [+1, +1, -1, -1, +1, +1, -1, -1],
    ),
    "coax_octo_x8": (
        [45.0, 45.0, 135.0, 135.0, 225.0, 225.0, 315.0, 315.0],
        [+1, -1, +1, -1, +1, -1, +1, -1],
        [+1, +1, -1, -1, +1, +1, -1, -1],
    ),
}


class ControlRedundancyInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    airframe_layout: Literal[
        "quad_x",
        "hex_pn_alternating",
        "hex_ppnnpn_non_alt",
        "octo_x",
        "coax_octo_x8",
    ]
    mtow_kg: float = Field(gt=0.1, le=20000.0)
    max_thrust_per_rotor_n: float = Field(gt=0.5)
    arm_radius_m: float = Field(default=0.5, gt=0.05)
    reaction_torque_coeff: float = Field(
        default=0.025,
        gt=0.002,
        le=0.2,
        description="反扭力臂系数 k_τ = Q_i / T_i (m)",
    )
    cant_angle_deg: float = Field(
        default=0.0,
        ge=-30.0,
        le=30.0,
        description="可选旋翼切向侧倾安装角 γ (°)，0表示纯平面旋翼",
    )
    cant_signs: list[int] | None = Field(
        default=None,
        description="可选侧倾方向符号列表(+1/-1)；非零侧倾角下禁止与反扭方向完全共线",
    )
    failed_rotor_index: int | None = Field(
        default=None,
        ge=0,
        description="指定失效桨编号(0..N-1)；None表示自动遍历全部桨输出最恶单发失效结果",
    )
    min_norm_torque_margin: float = Field(
        default=0.05,
        gt=0.005,
        le=0.3,
        description="额定悬停点三维六向最小归一化可控力矩球半径阈值 ε_τ",
    )

    @model_validator(mode="after")
    def _validate_redundancy_inputs(self) -> "ControlRedundancyInput":
        angles, spins, default_cant = _LAYOUT_SPECS[self.airframe_layout]
        n = len(angles)
        if self.failed_rotor_index is not None and self.failed_rotor_index >= n:
            raise ValueError(f"failed_rotor_index={self.failed_rotor_index} 越界，该构型旋翼数为 {n} (0..{n-1})")
        if self.cant_signs is not None:
            if len(self.cant_signs) != n or any(s not in (-1, 1) for s in self.cant_signs):
                raise ValueError(f"cant_signs 长度必须等于旋翼数 {n} 且元素仅限 +1 或 -1")
        if abs(self.cant_angle_deg) > 1e-9:
            cs = self.cant_signs if self.cant_signs is not None else default_cant
            if cs == spins or cs == [-s for s in spins]:
                raise ValueError(
                    "非零侧倾角构型的倾转符号向量(cant_signs)不得与反扭力矩方向(spins)完全共线，否则无法解耦偏航零空间或会抵消偏航力矩"
                )
            gamma = math.radians(self.cant_angle_deg)
            yaw_arms = [
                self.reaction_torque_coeff * math.cos(gamma) * s + self.arm_radius_m * math.sin(gamma) * c
                for s, c in zip(spins, cs)
            ]
            if max(abs(v) for v in yaw_arms) < 1e-4:
                raise ValueError("侧倾偏航力矩与反扭矩完全抵消，偏航通道失控")
        return self


class ControlRedundancyOutput(BaseModel):
    tool_handle: str
    num_rotors: int
    evaluated_failed_index: int
    nominal_twr: float
    hover_throttle_pct: float
    oei_4dof_max_thrust_n: float
    oei_4dof_twr: float
    oei_norm_torque_ball_radius: float
    oei_3dof_relaxed_yaw_twr: float
    static_4dof_controllable: bool
    all_rotors_4dof_controllable_count: int
    emergency_spinning_landable: bool
    rotor_thrust_allocation_n: list[float]
    diagnosis: str


def calc_multirotor_control_redundancy(inp: ControlRedundancyInput | dict[str, Any]) -> ControlRedundancyOutput:
    cfg = inp if isinstance(inp, ControlRedundancyInput) else ControlRedundancyInput.model_validate(inp)
    angles_deg, spins, default_cant = _LAYOUT_SPECS[cfg.airframe_layout]
    n = len(angles_deg)
    weight_n = cfg.mtow_kg * G0
    gamma = math.radians(cfg.cant_angle_deg)
    cos_g = math.cos(gamma)
    sin_g = math.sin(gamma)

    thetas = [math.radians(a) for a in angles_deg]
    cant_signs = cfg.cant_signs if cfg.cant_signs is not None else default_cant

    b_fz = [cos_g] * n
    b_mx = [cfg.arm_radius_m * cos_g * math.sin(t) for t in thetas]
    b_my = [-cfg.arm_radius_m * cos_g * math.cos(t) for t in thetas]
    if abs(cfg.cant_angle_deg) <= 1e-9:
        b_mz = [cfg.reaction_torque_coeff * float(s) for s in spins]
    else:
        b_mz = [
            cfg.reaction_torque_coeff * cos_g * float(s) + cfg.arm_radius_m * sin_g * float(c)
            for s, c in zip(spins, cant_signs)
        ]

    b_mat = np.array([b_fz, b_mx, b_my, b_mz], dtype=float)
    nominal_max_fz = n * cfg.max_thrust_per_rotor_n * cos_g
    nominal_twr = nominal_max_fz / weight_n
    hover_throttle_pct = (weight_n / nominal_max_fz) * 100.0

    scale_vec = np.array([weight_n * cfg.arm_radius_m, weight_n * cfg.arm_radius_m, weight_n * cfg.reaction_torque_coeff])

    per_rotor_eval: list[dict[str, Any]] = []
    for k in range(n):
        bounds = [(0.0, 0.0) if i == k else (0.0, cfg.max_thrust_per_rotor_n) for i in range(n)]

        # LP-1: Max 4-DOF zero-moment vertical lift
        res_4dof = linprog(-b_mat[0], A_eq=b_mat[1:4], b_eq=np.zeros(3), bounds=bounds, method="highs")
        if res_4dof.success:
            max_fz_4dof = max(0.0, float(-res_4dof.fun))
            alloc_vec = [max(0.0, float(v)) for v in res_4dof.x]
        else:
            max_fz_4dof = 0.0
            alloc_vec = [0.0] * n
        twr_4dof = max_fz_4dof / weight_n

        # LP-2: 6-orthogonal-direction inscribed torque ball radius at hover Fz = W
        r_ball_min = 0.0
        hover_alloc = alloc_vec
        if twr_4dof >= 1.0 - 1e-7:
            # First get clean nominal hover allocation at Fz = W, M = 0
            res_hov = linprog(
                np.ones(n),
                A_eq=b_mat,
                b_eq=np.array([weight_n, 0.0, 0.0, 0.0]),
                bounds=bounds,
                method="highs",
            )
            if res_hov.success:
                hover_alloc = [max(0.0, float(v)) for v in res_hov.x]

            dir_radii: list[float] = []
            for axis_idx in range(3):
                for sgn in (1.0, -1.0):
                    d_scaled = np.zeros(3, dtype=float)
                    d_scaled[axis_idx] = sgn * scale_vec[axis_idx]
                    a_eq = np.zeros((4, n + 1), dtype=float)
                    a_eq[:, :n] = b_mat
                    a_eq[1:4, n] = -d_scaled
                    b_eq = np.array([weight_n, 0.0, 0.0, 0.0], dtype=float)
                    c_obj = np.zeros(n + 1, dtype=float)
                    c_obj[n] = -1.0
                    res_ball = linprog(
                        c_obj,
                        A_eq=a_eq,
                        b_eq=b_eq,
                        bounds=bounds + [(0.0, None)],
                        method="highs",
                    )
                    alpha_max = max(0.0, float(-res_ball.fun)) if res_ball.success else 0.0
                    dir_radii.append(alpha_max)
            r_ball_min = min(dir_radii) if dir_radii else 0.0
            if r_ball_min < 1e-9:
                r_ball_min = 0.0

        # Relaxed 3-DOF (Fz, Mx=0, My=0, uncontrolled yaw) max TWR
        res_3dof = linprog(-b_mat[0], A_eq=b_mat[1:3], b_eq=np.zeros(2), bounds=bounds, method="highs")
        max_fz_3dof = max(0.0, float(-res_3dof.fun)) if res_3dof.success else 0.0
        twr_3dof = max_fz_3dof / weight_n

        is_4dof_ok = (twr_4dof >= 1.15) and (r_ball_min >= cfg.min_norm_torque_margin)
        is_3dof_landable = twr_3dof >= 1.05
        per_rotor_eval.append({
            "k": k,
            "max_fz_4dof": max_fz_4dof,
            "twr_4dof": twr_4dof,
            "r_ball_min": r_ball_min,
            "twr_3dof": twr_3dof,
            "is_4dof_ok": is_4dof_ok,
            "is_3dof_landable": is_3dof_landable,
            "alloc": hover_alloc,
        })

    controllable_count = sum(1 for item in per_rotor_eval if item["is_4dof_ok"])

    if cfg.failed_rotor_index is not None:
        chosen = per_rotor_eval[cfg.failed_rotor_index]
    else:
        # Worst-case single rotor failure: prioritize failed controllability, smallest torque ball radius, smallest 4DOF TWR
        chosen = min(
            per_rotor_eval,
            key=lambda item: (
                int(item["is_4dof_ok"]),
                round(item["r_ball_min"], 7),
                round(item["twr_4dof"], 7),
                -item["k"],
            ),
        )

    if chosen["is_4dof_ok"]:
        diag = (
            f"构型 {cfg.airframe_layout} 在 #{chosen['k']} 桨失效下满足全姿态 4-DOF 静态可控 "
            f"(OEI_4DOF_TWR={chosen['twr_4dof']:.3f}>=1.15, 六向力矩球半径 r_τ,min={chosen['r_ball_min']:.4f}>={cfg.min_norm_torque_margin}；"
            f"全机共 {controllable_count}/{n} 个单桨失效位具备完整 4-DOF 可控能力)。"
        )
    elif chosen["twr_4dof"] >= 1.0 and chosen["r_ball_min"] < cfg.min_norm_torque_margin:
        diag = (
            f"构型 {cfg.airframe_layout} 在 #{chosen['k']} 桨失效下虽零力矩剩余推重比达 {chosen['twr_4dof']:.3f}，"
            f"但六向可控力矩内切球半径 r_τ,min={chosen['r_ball_min']:.4f} < {cfg.min_norm_torque_margin}（零空间锁死在非负锥边界，丧失双向俯仰/偏航解耦裕度），"
            f"判定 4-DOF 完整姿态不可控（全机 {controllable_count}/{n} 位可控）；放弃偏航后 3-DOF 推重比为 {chosen['twr_3dof']:.3f}。"
        )
    elif chosen["is_3dof_landable"]:
        diag = (
            f"构型 {cfg.airframe_layout} 在 #{chosen['k']} 桨失效下丧失 4-DOF 零偏航悬停能力 (OEI_4DOF_TWR={chosen['twr_4dof']:.3f})，"
            f"但放弃偏航轴控制后 3-DOF 推重比达 {chosen['twr_3dof']:.3f}>=1.05，可通过高速自旋降级实施紧急迫降。"
        )
    else:
        diag = (
            f"构型 {cfg.airframe_layout} 在 #{chosen['k']} 桨失效下 4-DOF 推重比 ({chosen['twr_4dof']:.3f}) 与 "
            f"3-DOF 放宽偏航推重比 ({chosen['twr_3dof']:.3f}) 均不足以维持升力平衡，需配置整机应急降落伞。"
        )

    return ControlRedundancyOutput(
        tool_handle=_next_tool_handle("CTRL_REDUNDANCY"),
        num_rotors=n,
        evaluated_failed_index=int(chosen["k"]),
        nominal_twr=round(nominal_twr, 8),
        hover_throttle_pct=round(hover_throttle_pct, 6),
        oei_4dof_max_thrust_n=round(chosen["max_fz_4dof"], 8),
        oei_4dof_twr=round(chosen["twr_4dof"], 8),
        oei_norm_torque_ball_radius=round(chosen["r_ball_min"], 8),
        oei_3dof_relaxed_yaw_twr=round(chosen["twr_3dof"], 8),
        static_4dof_controllable=bool(chosen["is_4dof_ok"]),
        all_rotors_4dof_controllable_count=controllable_count,
        emergency_spinning_landable=bool(chosen["is_3dof_landable"]),
        rotor_thrust_allocation_n=[round(v, 6) for v in chosen["alloc"]],
        diagnosis=diag,
    )


# ============================================================================
# Tool 6: Decree 761 + CCAR-92 Full-Boundary Regulatory Classification Engine
# ============================================================================


class RegulatoryCheckInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    empty_weight_kg: float = Field(ge=0.0, le=50000.0, description="空机重量 m_empty (kg)，不含任务载荷")
    mtow_kg: float = Field(gt=0.0, le=50000.0, description="最大起飞重量 MTOW (kg)")
    max_speed_kmh: float = Field(default=60.0, gt=0.0, le=1200.0, description="最大平飞速度 (km/h)")
    max_agl_m: float = Field(default=120.0, ge=0.0, le=20000.0, description="计划最大运行真高 AGL (m)")
    operation_mode: Literal[
        "vlos_recreational",
        "vlos_industrial",
        "bvlos_cargo_or_inspection",
        "agricultural_plant_protection",
        "urban_passenger_carrying",
    ] = "vlos_industrial"
    is_passenger_carrying: bool = Field(default=False, description="是否载人飞行")
    is_novel_configuration: bool = Field(default=False, description="是否为多旋翼载人/复合翼/倾转旋翼等新颖适航构型")


class RegulatoryCheckOutput(BaseModel):
    tool_handle: str
    valid_input: bool
    contradiction_error: str
    weight_category_zh: Literal["微型", "轻型", "小型", "中型", "大型", "非法输入"]
    weight_category_code: Literal["Micro", "Light", "Small", "Medium", "Large", "Invalid"]
    ccar92_operation_category: Literal["开放类", "特定类", "审定类", "不适用"]
    airspace_type: Literal["适飞空域(真高<=120m非管制区)", "管制空域(需飞行前1日12时前申请)"]
    requires_airworthiness_cert: bool
    required_airworthiness_certificates: list[str]
    applicable_special_condition_clause: str
    requires_caac_pilot_license: bool
    pilot_qualification_requirement: str
    requires_operator_certificate: bool
    mandatory_national_standards: list[str]
    legal_basis_articles: list[str]


def check_uas_regulatory_classification(inp: RegulatoryCheckInput | dict[str, Any]) -> RegulatoryCheckOutput:
    cfg = inp if isinstance(inp, RegulatoryCheckInput) else RegulatoryCheckInput.model_validate(inp)
    handle = _next_tool_handle("REG_CHECK")

    if cfg.empty_weight_kg > cfg.mtow_kg:
        return RegulatoryCheckOutput(
            tool_handle=handle,
            valid_input=False,
            contradiction_error=(
                f"违反质量守恒物理定律：空机重量 ({cfg.empty_weight_kg} kg) 大于最大起飞重量 ({cfg.mtow_kg} kg)"
            ),
            weight_category_zh="非法输入",
            weight_category_code="Invalid",
            ccar92_operation_category="不适用",
            airspace_type="管制空域(需飞行前1日12时前申请)",
            requires_airworthiness_cert=False,
            required_airworthiness_certificates=[],
            applicable_special_condition_clause="",
            requires_caac_pilot_license=False,
            pilot_qualification_requirement="输入参数自相矛盾，请先修正空机重量与最大起飞重量",
            requires_operator_certificate=False,
            mandatory_national_standards=[],
            legal_basis_articles=["国务院令第761号第六十二条"],
        )

    is_pax = cfg.is_passenger_carrying or cfg.operation_mode == "urban_passenger_carrying"

    # Decree 761 Article 62 exact 5-class inequalities
    if (
        not is_pax
        and cfg.empty_weight_kg < 0.25
        and cfg.mtow_kg < 0.25
        and cfg.max_agl_m <= 50.0
        and cfg.max_speed_kmh <= 40.0
    ):
        cat_zh: Literal["微型", "轻型", "小型", "中型", "大型"] = "微型"
        cat_en: Literal["Micro", "Light", "Small", "Medium", "Large"] = "Micro"
    elif not is_pax and cfg.empty_weight_kg <= 4.0 and cfg.mtow_kg <= 7.0 and cfg.max_speed_kmh <= 100.0:
        cat_zh, cat_en = "轻型", "Light"
    elif not is_pax and cfg.empty_weight_kg <= 15.0 and cfg.mtow_kg <= 25.0:
        cat_zh, cat_en = "小型", "Small"
    elif cfg.mtow_kg <= 150.0:
        cat_zh, cat_en = "中型", "Medium"
    else:
        cat_zh, cat_en = "大型", "Large"

    # Airspace classification (Decree 761 Art. 19 & 26)
    in_controlled_airspace = (
        cfg.max_agl_m > 120.0
        or cat_en in {"Medium", "Large"}
        or is_pax
        or cfg.operation_mode == "bvlos_cargo_or_inspection"
    )
    airspace: Literal["适飞空域(真高<=120m非管制区)", "管制空域(需飞行前1日12时前申请)"] = (
        "管制空域(需飞行前1日12时前申请)" if in_controlled_airspace else "适飞空域(真高<=120m非管制区)"
    )

    # CCAR-92.7 Operation category
    if is_pax or (cat_en == "Large" and cfg.operation_mode == "bvlos_cargo_or_inspection"):
        op_cat: Literal["开放类", "特定类", "审定类"] = "审定类"
    elif cat_en in {"Micro", "Light"} and not in_controlled_airspace and cfg.operation_mode == "vlos_recreational":
        op_cat = "开放类"
    else:
        op_cat = "特定类"

    # Airworthiness certificates (Decree 761 Art. 8 & CCAR-92.301 / 92.327)
    req_airw = cat_en in {"Medium", "Large"} or is_pax
    if req_airw:
        airw_certs = ["型号合格证(TC)/补充型号合格证(STC)", "生产许可证(PC)", "适航证(AC)"]
        sc_clause = (
            "依据 CCAR-92 第92.327条制定等效安全水平《专用条件》（如载人多旋翼参考 SC-21-002 EH216-S，"
            "中型/大型货运复合翼参考 SC-21-003 TP500 / SC-21-004 V2000CG，倾转旋翼载人参考 SC-21-006 AE200-100）"
            if (cfg.is_novel_configuration or is_pax)
            else "按 CCAR-92 部 D 章及 AC-92-AA-2024-02 适航标准执行审定"
        )
    else:
        airw_certs = []
        sc_clause = "微/轻/小型非载人民用无人机无需取得适航许可，但必须符合强制性国家标准 GB 42590-2023"

    # Pilot license & agricultural plant protection exemption (Decree 761 Art. 16 & 17)
    is_agri = (cfg.operation_mode == "agricultural_plant_protection") and (not is_pax)
    if is_agri:
        req_pilot_license = False
        pilot_req = (
            "依据761号令第十六条第二款：从事常规农用无人驾驶航空器作业飞行活动的人员无需取得操控员执照，"
            "但应当由农用无人驾驶航空器系统生产者按照国务院民用航空、农业农村主管部门规定的内容进行培训和考核，合格后取得操作证书"
        )
    elif cat_en in {"Micro", "Light"} and not in_controlled_airspace and not is_pax:
        req_pilot_license = False
        pilot_req = "依据761号令第十七条：在适飞空域内操控微型、轻型民用无人驾驶航空器无需取得操控员执照，但应当熟练掌握操作方法并了解风险警示"
    elif cat_en in {"Micro", "Light"} and in_controlled_airspace and not is_pax:
        req_pilot_license = False
        pilot_req = "依据761号令第十七条：在管制空域内操控微型、轻型民用无人驾驶航空器应当具有完全民事行为能力并按照民航局规定经培训合格"
    else:
        req_pilot_license = True
        pilot_req = f"依据761号令第十六条第一款及CCAR-92 B章：操控{cat_zh}民用无人驾驶航空器必须依法申请取得相应等级民航局民用无人驾驶航空器操控员执照"

    # Operator certificate (Decree 761 Art. 11)
    if cfg.operation_mode == "vlos_recreational" and cat_en in {"Micro", "Light"} and not is_pax:
        req_oc = False
    elif is_agri:
        req_oc = False
    else:
        req_oc = True

    mandatory_stds = [
        "GB 42590-2023《民用无人驾驶航空器系统安全要求》",
        "GB 46750-2025《民用无人驾驶航空器系统运行识别规范》",
        "GB 46761-2025《民用无人驾驶航空器实名登记和激活要求》",
    ]
    basis = [
        "国务院令第761号第八条、第十一条、第十六条、第十七条、第十九条、第二十六条、第六十二条",
        "CCAR-92部第92.7条、第92.301条、第92.327条",
    ]

    return RegulatoryCheckOutput(
        tool_handle=handle,
        valid_input=True,
        contradiction_error="",
        weight_category_zh=cat_zh,
        weight_category_code=cat_en,
        ccar92_operation_category=op_cat,
        airspace_type=airspace,
        requires_airworthiness_cert=req_airw,
        required_airworthiness_certificates=airw_certs,
        applicable_special_condition_clause=sc_clause,
        requires_caac_pilot_license=req_pilot_license,
        pilot_qualification_requirement=pilot_req,
        requires_operator_certificate=req_oc,
        mandatory_national_standards=mandatory_stds,
        legal_basis_articles=basis,
    )


# ============================================================================
# Unified Tool Dispatcher & Grounded Text Formatter
# ============================================================================

TOOL_REGISTRY: dict[str, Any] = {
    "calc_isa_and_rotor_aerodynamics": calc_isa_and_rotor_aerodynamics,
    "calc_evtol_mission_sizing": calc_evtol_mission_sizing,
    "calc_composite_beam_margin": calc_composite_beam_margin,
    "calc_propulsion_thermal_budget": calc_propulsion_thermal_budget,
    "calc_multirotor_control_redundancy": calc_multirotor_control_redundancy,
    "check_uas_regulatory_classification": check_uas_regulatory_classification,
}

TOOL_INPUT_SCHEMAS: dict[str, type[BaseModel]] = {
    "calc_isa_and_rotor_aerodynamics": RotorAeroInput,
    "calc_evtol_mission_sizing": MissionSizingInput,
    "calc_composite_beam_margin": CompositeBeamInput,
    "calc_propulsion_thermal_budget": ThermalBudgetInput,
    "calc_multirotor_control_redundancy": ControlRedundancyInput,
    "check_uas_regulatory_classification": RegulatoryCheckInput,
}

_TOOL_INPUT_ALIAS_MAP: dict[str, str] = {
    "cruise_speed": "cruise_speed_kmh",
    "headwind_speed": "headwind_speed_kmh",
}


def execute_engineering_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    explicit_keys: set[str] | None = None,
) -> dict[str, Any]:
    if tool_name not in TOOL_REGISTRY:
        raise KeyError(f"Unknown engineering tool: {tool_name}")
    schema_cls = TOOL_INPUT_SCHEMAS[tool_name]
    parsed_input = schema_cls.model_validate(arguments)
    full_inputs = parsed_input.model_dump()
    raw_keys = set(explicit_keys) if explicit_keys is not None else set(arguments.keys())
    passed_keys = {_TOOL_INPUT_ALIAS_MAP.get(k, k) for k in raw_keys} & set(full_inputs.keys())
    applied_user_inputs = {k: full_inputs[k] for k in full_inputs if k in passed_keys}
    defaulted_inputs = {k: full_inputs[k] for k in full_inputs if k not in passed_keys}

    fn = TOOL_REGISTRY[tool_name]
    out = fn(parsed_input)
    payload = out.model_dump()
    payload["tool_name"] = tool_name
    payload["applied_user_inputs"] = applied_user_inputs
    payload["defaulted_inputs"] = defaulted_inputs
    payload["formatted_summary"] = format_tool_output_block(
        tool_name,
        out,
        applied_user_inputs=applied_user_inputs,
        defaulted_inputs=defaulted_inputs,
    )
    return payload


def _format_provenance_line(
    applied_user_inputs: dict[str, Any] | None,
    defaulted_inputs: dict[str, Any] | None,
) -> str:
    if applied_user_inputs is None and defaulted_inputs is None:
        return ""
    app_str = (
        ", ".join(f"{k}={v}" for k, v in (applied_user_inputs or {}).items())
        if applied_user_inputs
        else "无"
    )
    def_str = (
        ", ".join(f"{k}={v}" for k, v in (defaulted_inputs or {}).items())
        if defaulted_inputs
        else "无"
    )
    return f"\n[输入参数溯源] 用户实参: {app_str}；未指定默认假设: {def_str}。"


def format_tool_output_block(
    tool_name: str,
    out: BaseModel,
    *,
    applied_user_inputs: dict[str, Any] | None = None,
    defaulted_inputs: dict[str, Any] | None = None,
) -> str:
    """Format deterministic tool outputs with explicit SI units & input provenance for GroundedPhysicsVerifier & Synthesizer."""
    data = out.model_dump()
    handle = data["tool_handle"]
    prov_suffix = _format_provenance_line(applied_user_inputs, defaulted_inputs)
    if isinstance(out, RotorAeroOutput):
        cruise_str = (
            f"；巡航总电功率 P_cruise,elec = {out.cruise_electric_power_kw:.2f} kW"
            if out.cruise_electric_power_kw is not None
            else ""
        )
        return (
            f"[{handle}] 旋翼气动与ISA大气确定性校核结果："
            f"大气密度 ρ = {out.air_density_kg_m3:.4f} kg/m³，环境温度 T = {out.ambient_temp_c:.2f} °C ({out.ambient_temp_k:.2f} K)，"
            f"音速 a = {out.speed_of_sound_mps:.2f} m/s；"
            f"总旋翼盘面积 = {out.total_rotor_area_m2:.3f} m²，地面投影盘面积 = {out.projected_disk_area_m2:.3f} m²，"
            f"投影盘载荷 DL = {out.disk_loading_n_m2:.2f} N/m² ({out.disk_loading_kg_m2:.2f} kg/m²)；"
            f"悬停理想功率 = {out.hover_ideal_power_kw:.2f} kW，悬停气动轴功率 = {out.hover_shaft_power_kw:.2f} kW，"
            f"悬停总输入电功率 P_hover,elec = {out.hover_electric_power_kw:.2f} kW{cruise_str}；"
            f"叶尖线速度 = {out.tip_speed_mps:.2f} m/s，前进叶尖马赫数 M_tip = {out.advancing_tip_mach:.4f}，"
            f"75%半径雷诺数 Re_0.75 = {out.reynolds_75:.0f}。"
            + (f" 告警：{'；'.join(out.warnings)}" if out.warnings else "")
            + prov_suffix
        )
    if isinstance(out, MissionSizingOutput):
        return (
            f"[{handle}] 多阶段任务能量与质量闭合校核结果："
            f"航线地速 V_g = {out.ground_speed_kmh:.2f} km/h，巡航时间 = {out.cruise_time_min:.2f} min，"
            f"总任务时长 = {out.total_mission_time_min:.2f} min；"
            f"悬停耗能 = {out.hover_energy_kwh:.3f} kWh，过渡耗能 = {out.transition_energy_kwh:.3f} kWh，"
            f"巡航与备份耗能 = {out.cruise_and_reserve_energy_kwh:.3f} kWh，总任务电能量 E_total = {out.total_mission_energy_kwh:.3f} kWh；"
            f"电池包可用比能量 e_usable = {out.usable_pack_wh_kg:.2f} Wh/kg，所需电池质量 m_batt,req = {out.required_battery_mass_kg:.2f} kg "
            f"(占MTOW比例 {out.required_battery_fraction*100.0:.2f}%)，可用电池配额 = {out.available_battery_mass_kg:.2f} kg，"
            f"质量闭合裕度 Δm = {out.mass_closure_margin_kg:.2f} kg（闭合状态：{out.mass_budget_closed}），"
            f"悬停峰值放电倍率 C_peak = {out.peak_c_rate:.2f} C。"
            + (f" 告警：{'；'.join(out.warnings)}" if out.warnings else "")
            + prov_suffix
        )
    if isinstance(out, CompositeBeamOutput):
        return (
            f"[{handle}] 复合材料承力梁刚度与强度分级校核结果："
            f"限制载荷 F_limit = {out.limit_load_n:.2f} N，极限载荷 F_ult = {out.ultimate_load_n:.2f} N，"
            f"根部极限弯矩 M_root,ult = {out.root_ultimate_bending_moment_nm:.2f} N·m；"
            f"截面惯性矩 I = {out.moment_of_inertia_m4:.4e} m⁴，截面积 A = {out.cross_section_area_m2:.4e} m²，"
            f"单梁结构质量估算 = {out.beam_mass_est_kg:.3f} kg；"
            f"极限弯曲正应力 = {out.ultimate_bending_stress_mpa:.2f} MPa（许用 {out.allowable_stress_mpa:.2f} MPa，弯曲安全裕度 MS_bend = {out.margin_of_safety_bending:.3f}），"
            f"极限剪切应力 = {out.ultimate_shear_stress_mpa:.2f} MPa（许用 {out.allowable_shear_mpa:.2f} MPa，剪切安全裕度 MS_shear = {out.margin_of_safety_shear:.3f}），"
            f"极限微应变 = {out.ultimate_microstrain:.1f} με；"
            f"限制载荷尖端挠度 δ_limit = {out.limit_tip_deflection_mm:.2f} mm（挠跨比 {out.limit_deflection_to_span_ratio:.4f}），"
            f"刚度-强度综合合格：{out.passed_strength_and_stiffness}。"
            + (f" 告警：{'；'.join(out.warnings)}" if out.warnings else "")
            + prov_suffix
        )
    if isinstance(out, ThermalBudgetOutput):
        parts = [f"[{handle}] 电推进与电池双热路热管理校核结果：母线峰值电流 I_bus = {out.bus_current_a:.2f} A"]
        if out.battery_thermal is not None:
            b = out.battery_thermal
            adiab_b_note = "（绝热温升超200°C，绝热假设已失效，须依赖主动散热热阻设计）" if b.adiabatic_approximation_invalid else ""
            parts.append(
                f"【电池包】峰值产热功率 = {b.peak_heat_loss_w:.2f} W，持续产热功率 = {b.continuous_heat_loss_w:.2f} W，"
                f"PCM潜热容量 = {b.pcm_latent_capacity_j:.1f} J（相变状态：{b.pcm_phase_state}），"
                f"脉冲温升 ΔT = {b.temp_rise_k:.2f} K（即 {b.temp_rise_k:.2f} °C），末端温度 T_final = {b.final_temp_c:.2f} °C{adiab_b_note}，"
                f"最大许用热阻 = {b.max_allowable_thermal_resistance_k_w:.4f} K/W，最小所需换热面积 = {b.min_required_cooling_area_m2:.4f} m²，"
                f"热限合格：{b.within_thermal_limit}"
            )
        if out.drive_thermal is not None:
            d = out.drive_thermal
            adiab_d_note = "（绝热温升超200°C，绝热假设已失效，须依赖主动散热热阻设计）" if d.adiabatic_approximation_invalid else ""
            parts.append(
                f"【电驱ESC+电机】峰值损耗热功率 = {d.peak_heat_loss_w:.2f} W，持续热功率 = {d.continuous_heat_loss_w:.2f} W，"
                f"脉冲温升 ΔT = {d.temp_rise_k:.2f} K（即 {d.temp_rise_k:.2f} °C），末端温度 T_final = {d.final_temp_c:.2f} °C{adiab_d_note}，"
                f"最大许用热阻 = {d.max_allowable_thermal_resistance_k_w:.4f} K/W，最小所需换热面积 = {d.min_required_cooling_area_m2:.4f} m²，"
                f"热限合格：{d.within_thermal_limit}"
            )
        if out.warnings:
            parts.append(f"告警：{'；'.join(out.warnings)}")
        return "；".join(parts) + "。" + prov_suffix
    if isinstance(out, ControlRedundancyOutput):
        return (
            f"[{handle}] 多旋翼单发失效(OEI)控制分配与力矩球校核结果："
            f"旋翼数 = {out.num_rotors}，评估失效位 = #{out.evaluated_failed_index}，"
            f"完好标称推重比 = {out.nominal_twr:.3f}（悬停油门 {out.hover_throttle_pct:.1f}%）；"
            f"单发失效零力矩最大剩余升力 = {out.oei_4dof_max_thrust_n:.2f} N（OEI_4DOF_TWR = {out.oei_4dof_twr:.4f}），"
            f"额定悬停点六向最小归一化可控力矩球半径 r_τ,min = {out.oei_norm_torque_ball_radius:.4f}，"
            f"放宽偏航 3-DOF 推重比 = {out.oei_3dof_relaxed_yaw_twr:.4f}；"
            f"4-DOF 全姿态静态可控 = {out.static_4dof_controllable}（全机可控失效位数 {out.all_rotors_4dof_controllable_count}/{out.num_rotors}），"
            f"3-DOF 自旋紧急迫降可行 = {out.emergency_spinning_landable}。诊断：{out.diagnosis}"
            + prov_suffix
        )
    if isinstance(out, RegulatoryCheckOutput):
        if not out.valid_input:
            return f"[{handle}] 法规分类输入物理矛盾拦截：{out.contradiction_error}{prov_suffix}"
        certs = "、".join(out.required_airworthiness_certificates) if out.required_airworthiness_certificates else "免适航证（强制符合GB 42590-2023）"
        return (
            f"[{handle}] 761号令与CCAR-92法定分类与合规校核结果："
            f"机型分级 = {out.weight_category_zh}({out.weight_category_code})，CCAR-92运行分类 = {out.ccar92_operation_category}，"
            f"空域属性 = {out.airspace_type}；"
            f"是否需适航许可 = {out.requires_airworthiness_cert}（所需适航证件：{certs}；{out.applicable_special_condition_clause}）；"
            f"是否需民航局操控员执照 = {out.requires_caac_pilot_license}（{out.pilot_qualification_requirement}）；"
            f"是否需运营合格证(OC) = {out.requires_operator_certificate}。"
            + prov_suffix
        )
    return f"[{handle}] {data}{prov_suffix}"
