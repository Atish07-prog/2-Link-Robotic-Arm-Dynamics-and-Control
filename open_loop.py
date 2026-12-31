import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from dynamics import state_derivative, L1, L2


# --------------------------------
# 1. Initial conditions
# --------------------------------

q_initial = np.radians([30, 60])
q_dot_initial = np.array([0.0, 0.0])

X0 = np.concatenate((q_initial, q_dot_initial))

tau = np.array([0.0, 0.0])


# --------------------------------
# 2. Simulation parameters
# --------------------------------

t_start = 0
t_end = 10

t_eval = np.linspace(t_start, t_end, 1001)


# --------------------------------
# 3. Open-loop simulation
# --------------------------------

solution = solve_ivp(
    state_derivative,
    (t_start, t_end),
    X0,
    t_eval=t_eval,
    args=(tau,),
    rtol=1e-9,
    atol=1e-9
)

if not solution.success:
    raise RuntimeError(solution.message)


# --------------------------------
# 4. Extract state variables
# --------------------------------

t = solution.t

q1 = solution.y[0]
q2 = solution.y[1]

dq1 = solution.y[2]
dq2 = solution.y[3]


# --------------------------------
# 5. End-effector position
# --------------------------------

x = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)

y = L1 * np.sin(q1) + L2 * np.sin(q1 + q2)


# --------------------------------
# 6. Terminal output
# --------------------------------

print("OPEN-LOOP SIMULATION")
print("=" * 50)

print(f"Simulation successful: {solution.success}")

print("\nINITIAL JOINT ACCELERATIONS:")

initial_derivative = state_derivative(0, X0, tau)

print(initial_derivative[2:])

print("\nFINAL JOINT ANGLES:")

print(f"Joint 1: {np.degrees(q1[-1]):.6f} deg")
print(f"Joint 2: {np.degrees(q2[-1]):.6f} deg")

print("\nFINAL ANGULAR VELOCITIES:")

print(f"Joint 1: {dq1[-1]:.6f} rad/s")
print(f"Joint 2: {dq2[-1]:.6f} rad/s")

print("\nMAXIMUM ANGULAR VELOCITIES:")

print(f"Joint 1: {np.max(np.abs(dq1)):.6f} rad/s")
print(f"Joint 2: {np.max(np.abs(dq2)):.6f} rad/s")

print("\nFINAL END-EFFECTOR POSITION:")

print(f"X: {x[-1]:.6f} m")
print(f"Y: {y[-1]:.6f} m")


# --------------------------------
# 7. Joint angle plots
# --------------------------------

plt.figure(figsize=(10, 5))

plt.plot(t, np.degrees(q1), label="Joint 1")
plt.plot(t, np.degrees(q2), label="Joint 2")

plt.xlabel("Time (s)")
plt.ylabel("Joint Angle (deg)")
plt.title("Open-Loop Joint Angles")
plt.legend()
plt.grid()
plt.tight_layout()


# --------------------------------
# 8. Angular velocity plots
# --------------------------------

plt.figure(figsize=(10, 5))

plt.plot(t, dq1, label="Joint 1")
plt.plot(t, dq2, label="Joint 2")

plt.xlabel("Time (s)")
plt.ylabel("Angular Velocity (rad/s)")
plt.title("Open-Loop Angular Velocities")
plt.legend()
plt.grid()
plt.tight_layout()


# --------------------------------
# 9. End-effector trajectory
# --------------------------------

plt.figure(figsize=(7, 7))

plt.plot(x, y, label="End-effector trajectory")

plt.scatter(x[0], y[0], label="Start")
plt.scatter(x[-1], y[-1], label="End")

plt.xlabel("X Position (m)")
plt.ylabel("Y Position (m)")
plt.title("Open-Loop End-Effector Trajectory")
plt.axis("equal")
plt.legend()
plt.grid()
plt.tight_layout()

plt.show()
