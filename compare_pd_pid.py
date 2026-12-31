
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from dynamics import (
    mass_matrix,
    coriolis_matrix,
    gravity_vector
)

# --------------------------------
# 1. Simulation parameters
# --------------------------------

SIMULATION_TIME = 20.0
NUM_POINTS = 4001

t_eval = np.linspace(0, SIMULATION_TIME, NUM_POINTS)

q_initial = np.radians([30, 60])
q_dot_initial = np.array([0.0, 0.0])

q_desired = np.radians([45, 30])
q_dot_desired = np.array([0.0, 0.0])

X0 = np.concatenate((q_initial, q_dot_initial))

# --------------------------------
# 2. Controller gains
# --------------------------------

Kp = np.array([80.0, 60.0])
Kd = np.array([18.0, 12.0])
Ki = np.array([20.0, 15.0])

# --------------------------------
# 3. PD controller
# --------------------------------

def pd_controller(q, q_dot):

    error = q_desired - q
    error_dot = q_dot_desired - q_dot

    return Kp * error + Kd * error_dot


# --------------------------------
# 4. PID controller
# --------------------------------

def pid_controller(q, q_dot, integral_error):

    error = q_desired - q
    error_dot = q_dot_desired - q_dot

    return (
        Kp * error
        + Kd * error_dot
        + Ki * integral_error
    )


# --------------------------------
# 5. PD dynamics
# --------------------------------

def pd_dynamics(t, X):

    q = X[:2]
    q_dot = X[2:4]

    tau = pd_controller(q, q_dot)

    M = mass_matrix(q)
    C = coriolis_matrix(q, q_dot)
    G = gravity_vector(q)

    q_ddot = np.linalg.solve(
        M,
        tau - C @ q_dot - G
    )

    return np.concatenate((q_dot, q_ddot))


# --------------------------------
# 6. PID dynamics
# --------------------------------

def pid_dynamics(t, X):

    q = X[:2]
    q_dot = X[2:4]
    integral_error = X[4:6]

    tau = pid_controller(
        q, q_dot, integral_error
    )

    M = mass_matrix(q)
    C = coriolis_matrix(q, q_dot)
    G = gravity_vector(q)

    q_ddot = np.linalg.solve(
        M,
        tau - C @ q_dot - G
    )

    error = q_desired - q

    return np.concatenate((
        q_dot,
        q_ddot,
        error
    ))


# --------------------------------
# 7. Run PD simulation
# --------------------------------

pd_solution = solve_ivp(
    pd_dynamics,
    (0, SIMULATION_TIME),
    X0,
    t_eval=t_eval,
    rtol=1e-8,
    atol=1e-8
)

if not pd_solution.success:
    raise RuntimeError(pd_solution.message)


# --------------------------------
# 8. Run PID simulation
# --------------------------------

pid_X0 = np.concatenate((X0, np.zeros(2)))

pid_solution = solve_ivp(
    pid_dynamics,
    (0, SIMULATION_TIME),
    pid_X0,
    t_eval=t_eval,
    rtol=1e-8,
    atol=1e-8
)

if not pid_solution.success:
    raise RuntimeError(pid_solution.message)


# --------------------------------
# 9. Extract states
# --------------------------------

pd_q = pd_solution.y[:2]
pd_q_dot = pd_solution.y[2:4]

pid_q = pid_solution.y[:2]
pid_q_dot = pid_solution.y[2:4]


# --------------------------------
# 10. Calculate errors
# --------------------------------

pd_error = q_desired.reshape(2, 1) - pd_q
pid_error = q_desired.reshape(2, 1) - pid_q


# --------------------------------
# 11. Calculate control torques
# --------------------------------

pd_tau = np.zeros((2, len(t_eval)))
pid_tau = np.zeros((2, len(t_eval)))

for i in range(len(t_eval)):

    pd_tau[:, i] = pd_controller(
        pd_q[:, i],
        pd_q_dot[:, i]
    )

    pid_tau[:, i] = pid_controller(
        pid_q[:, i],
        pid_q_dot[:, i],
        pid_solution.y[4:6, i]
    )


# --------------------------------
# 12. Performance metrics
# --------------------------------

def calculate_settling_time(error, tolerance):

    tolerance = tolerance.reshape(2, 1)

    # Check whether both joints remain within tolerance
    # for every remaining time sample.

    within_tolerance = np.all(
        np.abs(error) <= tolerance,
        axis=0
    )

    # Find the last sample outside the tolerance.
    outside_indices = np.where(~within_tolerance)[0]

    if len(outside_indices) == 0:
        return t_eval[0]

    last_outside = outside_indices[-1]

    # If the final sample is outside tolerance,
    # settling has not occurred within the simulation.
    if last_outside == len(t_eval) - 1:
        return np.nan

    return t_eval[last_outside + 1]


def calculate_overshoot(q, desired):

    initial = q[:, 0]
    overshoot = np.zeros(2)

    for j in range(2):

        direction = np.sign(desired[j] - initial[j])

        if direction > 0:

            overshoot[j] = max(
                0,
                np.max(q[j]) - desired[j]
            )

        else:

            overshoot[j] = max(
                0,
                desired[j] - np.min(q[j])
            )

    return np.degrees(overshoot)


# 2% settling tolerance
tolerance = 0.02 * np.abs(q_desired - q_initial)

pd_settling = calculate_settling_time(
    pd_error, tolerance
)

pid_settling = calculate_settling_time(
    pid_error, tolerance
)

pd_overshoot = calculate_overshoot(
    pd_q, q_desired
)

pid_overshoot = calculate_overshoot(
    pid_q, q_desired
)


# --------------------------------
# 13. Print results
# --------------------------------

print("PD VS PID COMPARISON")
print("=" * 60)

for j in range(2):

    print(f"\nJOINT {j + 1}")

    print(
        f"PD final error:  "
        f"{np.degrees(pd_error[j, -1]):.6f} deg"
    )

    print(
        f"PID final error: "
        f"{np.degrees(pid_error[j, -1]):.6f} deg"
    )

    print(
        f"PD maximum torque:  "
        f"{np.max(np.abs(pd_tau[j])):.6f} Nm"
    )

    print(
        f"PID maximum torque: "
        f"{np.max(np.abs(pid_tau[j])):.6f} Nm"
    )

    print(
        f"PD overshoot:  {pd_overshoot[j]:.6f} deg"
    )

    print(
        f"PID overshoot: {pid_overshoot[j]:.6f} deg"
    )

print("\nSETTLING TIME")

print(
    f"PD:  {pd_settling:.4f} s"
    if not np.isnan(pd_settling)
    else "PD:  Did not settle within simulation time"
)

print(
    f"PID: {pid_settling:.4f} s"
    if not np.isnan(pid_settling)
    else "PID: Did not settle within simulation time"
)


# --------------------------------
# 14. Joint angle comparison
# --------------------------------

plt.figure(figsize=(10, 5))

for j in range(2):

    plt.plot(
        t_eval,
        np.degrees(pd_q[j]),
        label=f"Joint {j+1} PD"
    )

    plt.plot(
        t_eval,
        np.degrees(pid_q[j]),
        "--",
        label=f"Joint {j+1} PID"
    )

    plt.axhline(
        np.degrees(q_desired[j]),
        linestyle=":",
        label=f"Joint {j+1} desired"
    )

plt.xlabel("Time (s)")
plt.ylabel("Joint Angle (degrees)")
plt.title("PD vs PID Joint Tracking")
plt.legend()
plt.grid()
plt.tight_layout()


# --------------------------------
# 15. Error comparison
# --------------------------------

plt.figure(figsize=(10, 5))

for j in range(2):

    plt.plot(
        t_eval,
        np.degrees(pd_error[j]),
        label=f"Joint {j+1} PD"
    )

    plt.plot(
        t_eval,
        np.degrees(pid_error[j]),
        "--",
        label=f"Joint {j+1} PID"
    )

plt.xlabel("Time (s)")
plt.ylabel("Position Error (degrees)")
plt.title("PD vs PID Tracking Error")
plt.legend()
plt.grid()
plt.tight_layout()


# --------------------------------
# 16. Torque comparison
# --------------------------------

plt.figure(figsize=(10, 5))

for j in range(2):

    plt.plot(
        t_eval,
        pd_tau[j],
        label=f"Joint {j+1} PD"
    )

    plt.plot(
        t_eval,
        pid_tau[j],
        "--",
        label=f"Joint {j+1} PID"
    )

plt.xlabel("Time (s)")
plt.ylabel("Joint Torque (Nm)")
plt.title("PD vs PID Control Effort")
plt.legend()
plt.grid()
plt.tight_layout()

plt.show()

