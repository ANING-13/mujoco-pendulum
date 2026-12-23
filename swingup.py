"""MuJoCo 倒立摆小实验：能量整形摆起 + 离散 LQR 稳定。

模型（pendulum.xml）：1 自由度力矩驱动单摆，theta = 0 为竖直向上，theta = pi 为竖直向下，
力矩限幅 ±2 N·m，小于重力矩系数 mgl ≈ 4.4 N·m —— 不能靠静力矩把摆杆"掰"起来。

方法：
  1. 摆起阶段：能量整形（Åström–Furuta）。摆杆总能量 E = 0.5*I*w^2 + mgl*(cos(theta)-1)，
     E = 0 对应"恰好到达竖直向上并静止"。取 u = -k * E * w，由于 dE/dt = u*w，
     能量单调趋向 0；静止在最低点附近时给一个小的起步推力。
  2. 平衡阶段：进入平衡点邻域后切换到离散 LQR，增益 K 由 MuJoCo 有限差分线性化
     （mjd_transitionFD）得到的 (A, B) + DARE 迭代求得。
  3. 对照：纯线性 PD 反馈 u = -kp*sin(theta) - kd*w（kp 取得足够大以保证竖直位置线性稳定）。

评测：5 个初始角度（垂下 / ±0.5 rad / ±1.0 rad，初速度 0），每组仿真 8 s，
判据为最后 1 s 内始终 |theta| < 0.05 rad 且 |w| < 0.2 rad/s。

运行：python swingup.py   （需要 numpy、mujoco；无需 GPU / 图形界面）
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
XML_PATH = HERE / "pendulum.xml"

SIM_TIME = 8.0
TAIL_SECONDS = 1.0
TOL_ANGLE = 0.05  # rad
TOL_VEL = 0.2  # rad/s

# 能量整形与切换参数
K_ENERGY = 1.0
KICK_TORQUE = 0.8  # 静止在最低点时的起步推力
KICK_ANGLE = 2.5  # |theta| 超过该值视为"在底部附近"
KICK_VEL = 0.1
SWITCH_ANGLE = 0.5
SWITCH_VEL = 3.0

# LQR 权重（角度误差 / 角速度 / 力矩）
LQR_Q = np.diag([10.0, 1.0])
LQR_R = np.array([[0.1]])

INITIAL_ANGLES = [
    ("bottom", math.pi),
    ("bottom -0.5", math.pi - 0.5),
    ("bottom +0.5", math.pi + 0.5),
    ("bottom -1.0", math.pi - 1.0),
    ("bottom +1.0", math.pi + 1.0),
]


def wrap(angle: float) -> float:
    """把角度折回 (-pi, pi]，0 表示竖直向上。"""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def load_model():
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    return model


def system_params(model):
    """返回 (绕铰链的转动惯量 I, 重力矩系数 mgl, 力矩上限 u_max)。"""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    inertia = float(data.M[0])  # 1 自由度，质量矩阵即转动惯量
    data.qpos[0] = math.pi / 2.0  # 水平位置，重力矩 = mgl
    data.qvel[0] = 0.0
    mujoco.mj_forward(model, data)
    mgl = abs(float(data.qfrc_bias[0]))
    u_max = float(model.actuator_ctrlrange[0, 1])
    return inertia, mgl, u_max


def solve_lqr(model, q_weight=LQR_Q, r_weight=LQR_R, tol=1e-12, max_iter=5000):
    """由 MuJoCo 有限差分线性化 + DARE 迭代求离散 LQR 增益 K（1x2）。"""
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)
    n = 2 * model.nv
    a = np.zeros((n, n))
    b = np.zeros((n, model.nu))
    mujoco.mjd_transitionFD(model, data, 1e-6, True, a, b, None, None)

    p = q_weight.copy()
    for _ in range(max_iter):
        gain = np.linalg.solve(r_weight + b.T @ p @ b, b.T @ p @ a)
        p_next = q_weight + a.T @ p @ (a - b @ gain)
        if np.max(np.abs(p_next - p)) < tol:
            p = p_next
            break
        p = p_next
    return gain


class EnergyLQRController:
    """能量整形摆起 + 进入平衡点邻域后切 LQR。"""

    def __init__(self, model):
        self.inertia, self.mgl, self.u_max = system_params(model)
        self.k = solve_lqr(model)
        self.mode = "swing"

    def reset(self):
        self.mode = "swing"

    def __call__(self, theta: float, omega: float) -> float:
        if self.mode == "swing" and abs(theta) < SWITCH_ANGLE and abs(omega) < SWITCH_VEL:
            self.mode = "lqr"

        if self.mode == "lqr":
            u = -(self.k[0, 0] * theta + self.k[0, 1] * omega)
        else:
            energy = 0.5 * self.inertia * omega**2 + self.mgl * (math.cos(theta) - 1.0)
            u = -K_ENERGY * energy * omega
            if abs(theta) > KICK_ANGLE and abs(omega) < KICK_VEL:
                u += KICK_TORQUE
        return float(np.clip(u, -self.u_max, self.u_max))


class PDController:
    """对照：线性 PD 反馈（取 kp > mgl 使竖直位置线性稳定，并按临界阻尼配 kd）。"""

    def __init__(self, model):
        self.inertia, self.mgl, self.u_max = system_params(model)
        kp = 2.0 * self.mgl
        kd = 2.0 * math.sqrt(self.inertia * (kp - self.mgl))
        self.kp, self.kd = kp, kd
        self.mode = "pd"

    def reset(self):
        self.mode = "pd"

    def __call__(self, theta: float, omega: float) -> float:
        u = -self.kp * math.sin(theta) - self.kd * omega
        return float(np.clip(u, -self.u_max, self.u_max))


def run_episode(model, controller, theta0: float, sim_time: float = SIM_TIME):
    data = mujoco.MjData(model)
    data.qpos[0] = theta0
    data.qvel[0] = 0.0
    mujoco.mj_forward(model, data)
    controller.reset()

    dt = model.opt.timestep
    steps = int(round(sim_time / dt))
    times = np.zeros(steps)
    thetas = np.zeros(steps)
    omegas = np.zeros(steps)
    torques = np.zeros(steps)

    for i in range(steps):
        theta = wrap(float(data.qpos[0]))
        omega = float(data.qvel[0])
        u = controller(theta, omega)
        data.ctrl[0] = u
        mujoco.mj_step(model, data)
        times[i] = i * dt
        thetas[i] = wrap(float(data.qpos[0]))
        omegas[i] = float(data.qvel[0])
        torques[i] = u

    inside = (np.abs(thetas) < TOL_ANGLE) & (np.abs(omegas) < TOL_VEL)
    tail = inside[-int(round(TAIL_SECONDS / dt)) :]
    success = bool(np.all(tail))

    settle_time = None
    if success:
        # 最后一次进入并保持在容差内的时间
        outside = np.where(~inside)[0]
        last_out = int(outside[-1]) if len(outside) else -1
        settle_idx = last_out + 1
        settle_time = float(times[settle_idx]) if settle_idx < steps else None

    max_abs_torque = float(np.max(np.abs(torques)))
    return {
        "theta0": theta0,
        "mode_end": getattr(controller, "mode", ""),
        "success": success,
        "settle_time_s": None if settle_time is None else round(settle_time, 3),
        "final_theta": round(float(thetas[-1]), 4),
        "final_omega": round(float(omegas[-1]), 4),
        "max_abs_torque": round(max_abs_torque, 3),
    }


def evaluate(model, name: str, controller) -> dict:
    episodes = []
    for label, theta0 in INITIAL_ANGLES:
        result = run_episode(model, controller, theta0)
        result["label"] = label
        episodes.append(result)
    settle_times = [e["settle_time_s"] for e in episodes if e["settle_time_s"] is not None]
    summary = {
        "controller": name,
        "success": sum(e["success"] for e in episodes),
        "total": len(episodes),
        "mean_settle_time_s": round(float(np.mean(settle_times)), 3) if settle_times else None,
        "max_settle_time_s": max(settle_times) if settle_times else None,
        "episodes": episodes,
    }
    return summary


def fmt_time(value):
    return "  -  " if value is None else f"{value:5.2f}"


def print_summary(summary: dict):
    print(f"\n[{summary['controller']}] 成功 {summary['success']}/{summary['total']}"
          f"  平均稳定时间 {summary['mean_settle_time_s']} s")
    for e in summary["episodes"]:
        flag = "PASS" if e["success"] else "FAIL"
        print(f"  {e['label']:<13} theta0={e['theta0']:.3f}  {flag}  "
              f"settle={fmt_time(e['settle_time_s'])} s  "
              f"max|u|={e['max_abs_torque']:.2f}  final=({e['final_theta']:+.3f}, {e['final_omega']:+.3f})")


def main():
    model = load_model()
    inertia, mgl, u_max = system_params(model)
    print(f"模型参数: I={inertia:.4f} kg·m², mgl={mgl:.4f} N·m, 力矩限幅=±{u_max:.1f} N·m")

    results = {
        "model": {
            "inertia": round(inertia, 6),
            "mgl": round(mgl, 6),
            "u_max": u_max,
            "timestep": model.opt.timestep,
            "sim_time_s": SIM_TIME,
        },
        "criteria": {
            "tail_seconds": TAIL_SECONDS,
            "tol_angle_rad": TOL_ANGLE,
            "tol_omega_rad_s": TOL_VEL,
        },
        "controllers": {},
    }

    for name, factory in [("energy_shaping+lqr", EnergyLQRController), ("pd_baseline", PDController)]:
        summary = evaluate(model, name, factory(model))
        print_summary(summary)
        results["controllers"][name] = summary

    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {out_path}")


if __name__ == "__main__":
    main()
