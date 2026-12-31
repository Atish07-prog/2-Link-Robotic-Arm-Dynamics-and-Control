import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

import dynamics
from trajectory import desired_trajectory


# --------------------------------
# 1. Actual robot parameters
# --------------------------------

actual_m1 = 1.0
actual_m2 = 0.8

# --------------------------------
# 2. Estimated controller parameters
# --------------------------------

estimated_m1 = 1.2
estimated_m2 = 0.6

# --------------------------------
# 3. Controller gains
# --------------------------------

Kp = np.array([100.0, 80.0])
Kd = np.array([25.0, 20.0])

T = 5.0

q_initial = np.radians([30, 60])
q_dot_initial = np.zeros(2)


# --------------------------------
# 4. Parameter configuration
# --------------------------------

def configure_model(m1, m2):

    dynamics.m1 = m1
    dynamics.m2 = m2

    dynamics.r1 = dynamics.L1 / 2
    dynamics.r2 = dynamics.L2 / 2

    dynamics.I1 = m1 * dynamics.L1**2 / 12
    dynamics.I2 = m2 * dynamics.L2**2 / 12


# --------------------------------
# 5. Computed torque controller
# --------------------------------

def controller(t, q, q_dot):

    q_d, q_dot_d, q_ddot_d = desired_trajectory(t)

    error = q_d - q
    error_dot = q_dot_d - q_dot

    v = q_ddot_d + Kd * error_dot + Kp * error

    M = dynamics.mass_matrix(q)
    C = dynamics.coriolis_matrix(q, q_dot)
    G = dynamics.gravity_vector(q)

    tau = M @ v + C @ q_dot + G

    return tau


# --------------------------------
# 6. Actual robot dynamics
# --------------------------------

def robot_dynamics(t, X):

    q = X[:2]
    q_dot = X[2:]

    tau = controller(t, q, q_dot)

    # Calculate actual robot dynamics
    configure_model(actual_m1, actual_m2)

    M = dynamics.mass_matrix(q)
    C = dynamics.coriolis_matrix(q, q_dot)
    G = dynamics.gravity_vector(q)

    q_ddot = np.linalg.solve(
        M,
        tau - C @ q_dot - G
    )

    # Restore estimated parameters
    configure_model(estimated_m1, estimated_m2)

    return np.concatenate((q_dot, q_ddot))


# --------------------------------
# 7. Simulation
# --------------------------------

configure_model(estimated_m1, estimated_m2)

X_initial = np.concatenate((q_initial, q_dot_initial))

t_eval = np.linspace(0, T, 2001)

solution = solve_ivp(
    robot_dynamics,
    [0, T],
    X_initial,
    t_eval=t_eval,
    rtol=1e-9,
    atol=1e-9
)

if not solution.success:
    raise RuntimeError(solution.message)


# --------------------------------
# 8. Tracking error
# --------------------------------

q_actual = solution.y[:2]

q_desired = np.zeros_like(q_actual)

for i, t in enumerate(t_eval):
    q_desired[:, i] = desired_trajectory(t)[0]

error = np.degrees(q_desired - q_actual)

print("CTC ROBUSTNESS TEST - MASS MISMATCH")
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
# 9. Plot tracking errors
# --------------------------------

plt.figure(figsize=(10, 5))

plt.plot(t_eval, error[0], label="Joint 1")
plt.plot(t_eval, error[1], label="Joint 2")

plt.xlabel("Time (s)")
plt.ylabel("Tracking Error (degrees)")
plt.title("CTC Robustness - Mass Mismatch")
plt.legend()
plt.grid()

plt.show()
