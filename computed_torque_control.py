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
# 2. Computed Torque Controller
# --------------------------------

def computed_torque_controller(t, q, q_dot):

    q_desired, q_dot_desired, q_ddot_desired = (
        desired_trajectory(t)
    )

    error = q_desired - q
    error_dot = q_dot_desired - q_dot

    # Desired acceleration with feedback correction
    v = q_ddot_desired + Kd * error_dot + Kp * error

    # Robot dynamic model
    M = mass_matrix(q)
    C = coriolis_matrix(q, q_dot)
    G = gravity_vector(q)

    # Computed torque control law
    tau = M @ v + C @ q_dot + G

    return tau


# --------------------------------
# 3. System dynamics
# --------------------------------

def closed_loop_dynamics(t, X):

    q = X[:2]
    q_dot = X[2:]

    tau = computed_torque_controller(t, q, q_dot)

    M = mass_matrix(q)
    C = coriolis_matrix(q, q_dot)
    G = gravity_vector(q)

    q_ddot = np.linalg.solve(
        M,
        tau - C @ q_dot - G
    )

    return np.concatenate((q_dot, q_ddot))


# --------------------------------
# 4. Simulation
# --------------------------------

X_initial = np.concatenate((
    q_initial,
    q_dot_initial
))

t_eval = np.linspace(0, T, 2001)

solution = solve_ivp(
    closed_loop_dynamics,
    [0, T],
    X_initial,
    t_eval=t_eval,
    rtol=1e-9,
    atol=1e-9
)

if not solution.success:
    raise RuntimeError(solution.message)


# --------------------------------
# 5. Extract results
# --------------------------------

q_actual = solution.y[:2]
q_dot_actual = solution.y[2:]

q_desired = np.zeros_like(q_actual)
q_dot_desired = np.zeros_like(q_actual)
q_ddot_desired = np.zeros_like(q_actual)

torque = np.zeros_like(q_actual)

for i, t in enumerate(t_eval):

    q_desired[:, i], q_dot_desired[:, i], q_ddot_desired[:, i] = (
        desired_trajectory(t)
    )

    torque[:, i] = computed_torque_controller(
        t,
        q_actual[:, i],
        q_dot_actual[:, i]
    )


# --------------------------------
# 6. Calculate tracking errors
# --------------------------------

error = q_desired - q_actual

error_degrees = np.degrees(error)

for i in range(2):

    final_error = error_degrees[i, -1]
    maximum_error = np.max(np.abs(error_degrees[i]))
    rms_error = np.sqrt(np.mean(error_degrees[i]**2))
    maximum_torque = np.max(np.abs(torque[i]))

    print(f"\nJOINT {i + 1}")

    print(f"Final position error: {final_error:.6f} deg")
    print(f"Maximum position error: {maximum_error:.6f} deg")
    print(f"RMS position error: {rms_error:.6f} deg")
    print(f"Maximum torque: {maximum_torque:.6f} Nm")


# --------------------------------
# 7. Plot desired vs actual angles
# --------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    t_eval,
    np.degrees(q_desired[0]),
    label="Joint 1 Desired"
)

plt.plot(
    t_eval,
    np.degrees(q_actual[0]),
    "--",
    label="Joint 1 Actual"
)

plt.plot(
    t_eval,
    np.degrees(q_desired[1]),
    label="Joint 2 Desired"
)

plt.plot(
    t_eval,
    np.degrees(q_actual[1]),
    "--",
    label="Joint 2 Actual"
)

plt.xlabel("Time (s)")
plt.ylabel("Joint Angle (degrees)")
plt.title("Computed Torque Control - Trajectory Tracking")
plt.legend()
plt.grid()

plt.show()


# --------------------------------
# 8. Plot tracking errors
# --------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    t_eval,
    error_degrees[0],
    label="Joint 1 Error"
)

plt.plot(
    t_eval,
    error_degrees[1],
    label="Joint 2 Error"
)

plt.xlabel("Time (s)")
plt.ylabel("Tracking Error (degrees)")
plt.title("Computed Torque Control - Tracking Error")
plt.legend()
plt.grid()

plt.show()


# --------------------------------
# 9. Plot control torques
# --------------------------------

plt.figure(figsize=(10, 5))

plt.plot(t_eval, torque[0], label="Joint 1 Torque")
plt.plot(t_eval, torque[1], label="Joint 2 Torque")

plt.xlabel("Time (s)")
plt.ylabel("Torque (Nm)")
plt.title("Computed Torque Control - Joint Torques")
plt.legend()
plt.grid()

plt.show()
