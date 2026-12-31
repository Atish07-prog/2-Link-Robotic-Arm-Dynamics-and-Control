import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from dynamics import (
    mass_matrix,
    coriolis_matrix,
    gravity_vector
)

from trajectory import desired_trajectory


# --------------------------------
# 1. Simulation parameters
# --------------------------------

T = 5.0

q_initial = np.radians([30, 60])
q_dot_initial = np.zeros(2)

Kp = np.array([100.0, 80.0])
Kd = np.array([25.0, 20.0])


# --------------------------------
# 2. External disturbance
# --------------------------------

disturbance = np.array([2.0, -1.0])

disturbance_start = 2.0
disturbance_end = 3.0


def external_disturbance(t):

    if disturbance_start <= t <= disturbance_end:
        return disturbance

    return np.zeros(2)


# --------------------------------
# 3. Computed Torque Controller
# --------------------------------

def computed_torque_controller(t, q, q_dot):

    q_d, q_dot_d, q_ddot_d = desired_trajectory(t)

    error = q_d - q
    error_dot = q_dot_d - q_dot

    v = q_ddot_d + Kd * error_dot + Kp * error

    M = mass_matrix(q)
    C = coriolis_matrix(q, q_dot)
    G = gravity_vector(q)

    tau = M @ v + C @ q_dot + G

    return tau


# --------------------------------
# 4. Actual robot dynamics
# --------------------------------

def robot_dynamics(t, X):

    q = X[:2]
    q_dot = X[2:]

    tau = computed_torque_controller(t, q, q_dot)

    M = mass_matrix(q)
    C = coriolis_matrix(q, q_dot)
    G = gravity_vector(q)

    tau_ext = external_disturbance(t)

    q_ddot = np.linalg.solve(
        M,
        tau + tau_ext - C @ q_dot - G
    )

    return np.concatenate((q_dot, q_ddot))


# --------------------------------
# 5. Run simulation
# --------------------------------

X_initial = np.concatenate((
    q_initial,
    q_dot_initial
))

t_eval = np.linspace(0, T, 2001)

solution = solve_ivp(
    robot_dynamics,
    [0, T],
    X_initial,
    t_eval=t_eval,
    rtol=1e-9,
    atol=1e-9,
    max_step=0.005
)

if not solution.success:
    raise RuntimeError(solution.message)


# --------------------------------
# 6. Extract results
# --------------------------------

q_actual = solution.y[:2]
q_dot_actual = solution.y[2:]

q_desired = np.zeros_like(q_actual)

for i, t in enumerate(t_eval):

    q_desired[:, i] = desired_trajectory(t)[0]


# --------------------------------
# 7. Calculate tracking errors
# --------------------------------

error = np.degrees(q_desired - q_actual)

print("CTC ROBUSTNESS TEST - EXTERNAL DISTURBANCE")
print("=" * 55)

for i in range(2):

    final_error = error[i, -1]
    max_error = np.max(np.abs(error[i]))
    rms_error = np.sqrt(np.mean(error[i]**2))

    print(f"\nJOINT {i + 1}")

    print(f"Final error: {final_error:.6f} deg")
    print(f"Maximum error: {max_error:.6f} deg")
    print(f"RMS error: {rms_error:.6f} deg")


# --------------------------------
# 8. Plot tracking errors
# --------------------------------

plt.figure(figsize=(10, 5))

plt.plot(t_eval, error[0], label="Joint 1")
plt.plot(t_eval, error[1], label="Joint 2")

plt.axvline(2.0, linestyle="--", label="Disturbance starts")
plt.axvline(3.0, linestyle="--", label="Disturbance ends")

plt.xlabel("Time (s)")
plt.ylabel("Tracking Error (degrees)")
plt.title("CTC Robustness - External Disturbance")
plt.legend()
plt.grid()

plt.show()


# --------------------------------
# 9. Plot desired vs actual angles
# --------------------------------

plt.figure(figsize=(10, 6))

for i in range(2):

    plt.plot(
        t_eval,
        np.degrees(q_desired[i]),
        label=f"Joint {i+1} Desired"
    )

    plt.plot(
        t_eval,
        np.degrees(q_actual[i]),
        "--",
        label=f"Joint {i+1} Actual"
    )

plt.xlabel("Time (s)")
plt.ylabel("Joint Angle (degrees)")
plt.title("CTC Tracking Under External Disturbance")
plt.legend()
plt.grid()

plt.show()
