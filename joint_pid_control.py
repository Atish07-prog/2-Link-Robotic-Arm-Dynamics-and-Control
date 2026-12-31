
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from dynamics import (
    mass_matrix,
    coriolis_matrix,
    gravity_vector,
    L1,
    L2
)

# --------------------------------
# 1. Initial conditions
# --------------------------------

q_initial = np.radians([30, 60])
q_dot_initial = np.array([0.0, 0.0])

X0 = np.concatenate((
    q_initial,
    q_dot_initial,
    np.zeros(2)  # Integral error
))

q_desired = np.radians([45, 30])
q_dot_desired = np.array([0.0, 0.0])

# --------------------------------
# 2. PID gains
# --------------------------------

Kp = np.array([80.0, 60.0])
Kd = np.array([18.0, 12.0])
Ki = np.array([20.0, 15.0])

# --------------------------------
# 3. PID controller
# --------------------------------

def pid_controller(q, q_dot, integral_error):

    error = q_desired - q
    error_dot = q_dot_desired - q_dot

    tau = (
        Kp * error
        + Kd * error_dot
        + Ki * integral_error
    )

    return tau, error


# --------------------------------
# 4. Robot state derivative
# --------------------------------

def controlled_dynamics(t, X):

    q = X[:2]
    q_dot = X[2:4]
    integral_error = X[4:6]

    tau, error = pid_controller(
        q, q_dot, integral_error
    )

    M = mass_matrix(q)
    C = coriolis_matrix(q, q_dot)
    G = gravity_vector(q)

    q_ddot = np.linalg.solve(
        M,
        tau - C @ q_dot - G
    )

    return np.concatenate((
        q_dot,
        q_ddot,
        error
    ))


# --------------------------------
# 5. Run simulation
# --------------------------------

t_eval = np.linspace(0, 10, 2001)

solution = solve_ivp(
    controlled_dynamics,
    (0, 10),
    X0,
    t_eval=t_eval,
    rtol=1e-8,
    atol=1e-8
)

if not solution.success:
    raise RuntimeError(solution.message)

t = solution.t

q1 = solution.y[0]
q2 = solution.y[1]

dq1 = solution.y[2]
dq2 = solution.y[3]

# --------------------------------
# 6. Calculate errors
# --------------------------------

error1 = np.degrees(q_desired[0] - q1)
error2 = np.degrees(q_desired[1] - q2)

# --------------------------------
# 7. End-effector position
# --------------------------------

x = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
y = L1 * np.sin(q1) + L2 * np.sin(q1 + q2)

# --------------------------------
# 8. Print results
# --------------------------------

print("JOINT-SPACE PID CONTROL")
print("=" * 50)

print("\nDESIRED JOINT ANGLES:")
print(f"Joint 1: {np.degrees(q_desired[0]):.4f} deg")
print(f"Joint 2: {np.degrees(q_desired[1]):.4f} deg")

print("\nFINAL JOINT ANGLES:")
print(f"Joint 1: {np.degrees(q1[-1]):.4f} deg")
print(f"Joint 2: {np.degrees(q2[-1]):.4f} deg")

print("\nFINAL POSITION ERRORS:")
print(f"Joint 1: {error1[-1]:.6f} deg")
print(f"Joint 2: {error2[-1]:.6f} deg")

print("\nFINAL ANGULAR VELOCITIES:")
print(f"Joint 1: {dq1[-1]:.6f} rad/s")
print(f"Joint 2: {dq2[-1]:.6f} rad/s")

print("\nFINAL END-EFFECTOR POSITION:")
print(f"X: {x[-1]:.6f} m")
print(f"Y: {y[-1]:.6f} m")

# --------------------------------
# 9. Plot joint angles
# --------------------------------

plt.figure(figsize=(10, 5))

plt.plot(t, np.degrees(q1), label="Joint 1 actual")
plt.plot(t, np.degrees(q2), label="Joint 2 actual")

plt.axhline(
    np.degrees(q_desired[0]),
    linestyle="--",
    label="Joint 1 desired"
)

plt.axhline(
    np.degrees(q_desired[1]),
    linestyle="--",
    label="Joint 2 desired"
)

plt.xlabel("Time (s)")
plt.ylabel("Joint Angle (degrees)")
plt.title("Joint-Space PID Control")
plt.legend()
plt.grid()
plt.tight_layout()

# --------------------------------
# 10. Plot tracking errors
# --------------------------------

plt.figure(figsize=(10, 5))

plt.plot(t, error1, label="Joint 1 error")
plt.plot(t, error2, label="Joint 2 error")

plt.xlabel("Time (s)")
plt.ylabel("Position Error (degrees)")
plt.title("PID Tracking Error")
plt.legend()
plt.grid()
plt.tight_layout()

plt.show()
