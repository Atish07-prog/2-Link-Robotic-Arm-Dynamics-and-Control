import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from dynamics import (
    mass_matrix,
    coriolis_matrix,
    gravity_vector
)

from trajectory import (
    desired_trajectory,
    T,
    q_initial
)

# --------------------------------
# 1. Simulation parameters
# --------------------------------

SIMULATION_TIME = T

t_eval = np.linspace(
    0,
    SIMULATION_TIME,
    2001
)

# Initial joint velocities
q_dot_initial = np.array([0.0, 0.0])

# Initial state
X0 = np.concatenate((
    q_initial,
    q_dot_initial
))


# --------------------------------
# 2. Controller gains
# --------------------------------

Kp = np.array([100.0, 80.0])
Kd = np.array([25.0, 20.0])


# --------------------------------
# 3. PD trajectory tracking controller
# --------------------------------

def trajectory_controller(t, q, q_dot):

    # Get desired position and velocity
    q_desired, q_dot_desired = desired_trajectory(t)

    # Calculate position error
    error = q_desired - q

    # Calculate velocity error
    error_dot = q_dot_desired - q_dot

    # PD control law
    tau = Kp * error + Kd * error_dot

    return tau


# --------------------------------
# 4. Closed-loop system dynamics
# --------------------------------

def system_dynamics(t, X):

    q = X[:2]
    q_dot = X[2:4]

    # Calculate control torque
    tau = trajectory_controller(
        t,
        q,
        q_dot
    )

    # Get dynamic model
    M = mass_matrix(q)
    C = coriolis_matrix(q, q_dot)
    G = gravity_vector(q)

    # Calculate joint acceleration
    q_ddot = np.linalg.solve(
        M,
        tau - C @ q_dot - G
    )

    return np.concatenate((
        q_dot,
        q_ddot
    ))


# --------------------------------
# 5. Run simulation
# --------------------------------

solution = solve_ivp(
    system_dynamics,
    (0, SIMULATION_TIME),
    X0,
    t_eval=t_eval,
    rtol=1e-8,
    atol=1e-8
)

if not solution.success:
    raise RuntimeError(solution.message)


# --------------------------------
# 6. Extract actual joint motion
# --------------------------------

q_actual = solution.y[:2]
q_dot_actual = solution.y[2:4]


# --------------------------------
# 7. Generate desired joint motion
# --------------------------------

q_desired = np.zeros_like(q_actual)
q_dot_desired = np.zeros_like(q_dot_actual)

for i, t in enumerate(t_eval):

    q_desired[:, i], q_dot_desired[:, i] = (
        desired_trajectory(t)
    )


# --------------------------------
# 8. Calculate tracking errors
# --------------------------------

position_error = q_desired - q_actual

velocity_error = q_dot_desired - q_dot_actual


# --------------------------------
# 9. Calculate control torques
# --------------------------------

torque = np.zeros_like(q_actual)

for i, t in enumerate(t_eval):

    torque[:, i] = trajectory_controller(
        t,
        q_actual[:, i],
        q_dot_actual[:, i]
    )


# --------------------------------
# 10. Print performance metrics
# --------------------------------

print("TRAJECTORY TRACKING RESULTS")
print("=" * 60)

for j in range(2):

    final_error = np.degrees(
        position_error[j, -1]
    )

    maximum_error = np.degrees(
        np.max(np.abs(position_error[j]))
    )

    rms_error = np.degrees(
        np.sqrt(np.mean(position_error[j]**2))
    )

    maximum_torque = np.max(
        np.abs(torque[j])
    )

    print(f"\nJOINT {j + 1}")

    print(
        f"Final position error: "
        f"{final_error:.6f} deg"
    )

    print(
        f"Maximum position error: "
        f"{maximum_error:.6f} deg"
    )

    print(
        f"RMS position error: "
        f"{rms_error:.6f} deg"
    )

    print(
        f"Maximum torque: "
        f"{maximum_torque:.6f} Nm"
    )


# --------------------------------
# 11. Plot joint position tracking
# --------------------------------

plt.figure(figsize=(10, 5))

for j in range(2):

    plt.plot(
        t_eval,
        np.degrees(q_desired[j]),
        "--",
        label=f"Joint {j+1} Desired"
    )

    plt.plot(
        t_eval,
        np.degrees(q_actual[j]),
        label=f"Joint {j+1} Actual"
    )

plt.xlabel("Time (s)")
plt.ylabel("Joint Angle (degrees)")
plt.title("Joint-Space Trajectory Tracking")
plt.legend()
plt.grid()
plt.tight_layout()


# --------------------------------
# 12. Plot tracking errors
# --------------------------------

plt.figure(figsize=(10, 5))

for j in range(2):

    plt.plot(
        t_eval,
        np.degrees(position_error[j]),
        label=f"Joint {j+1}"
    )

plt.xlabel("Time (s)")
plt.ylabel("Position Error (degrees)")
plt.title("Trajectory Tracking Errors")
plt.legend()
plt.grid()
plt.tight_layout()


# --------------------------------
# 13. Plot control torques
# --------------------------------

plt.figure(figsize=(10, 5))

for j in range(2):

    plt.plot(
        t_eval,
        torque[j],
        label=f"Joint {j+1}"
    )

plt.xlabel("Time (s)")
plt.ylabel("Torque (Nm)")
plt.title("Control Torque During Trajectory Tracking")
plt.legend()
plt.grid()
plt.tight_layout()

plt.show()
