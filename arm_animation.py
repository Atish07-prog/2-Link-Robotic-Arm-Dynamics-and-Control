import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.integrate import solve_ivp

from dynamics import state_derivative, L1, L2

# --------------------------------
# 1. Initial conditions
# --------------------------------

q_initial = np.radians([30, 60])
q_dot_initial = np.array([0.0, 0.0])

X0 = np.concatenate((q_initial, q_dot_initial))

tau = np.array([0.0, 0.0])

t_start = 0
t_end = 10

# --------------------------------
# 2. Simulate the robotic arm
# --------------------------------

t_eval = np.linspace(t_start, t_end, 501)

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

t = solution.t

q1 = solution.y[0]
q2 = solution.y[1]

# --------------------------------
# 3. Calculate link positions
# --------------------------------

x1 = L1 * np.cos(q1)
y1 = L1 * np.sin(q1)

x2 = x1 + L2 * np.cos(q1 + q2)
y2 = y1 + L2 * np.sin(q1 + q2)

# --------------------------------
# 4. Create figure
# --------------------------------

fig, ax = plt.subplots(figsize=(7, 7))

ax.set_xlim(-(L1 + L2 + 0.2), L1 + L2 + 0.2)
ax.set_ylim(-(L1 + L2 + 0.2), L1 + L2 + 0.2)

ax.set_aspect("equal")
ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_title("2-Link Robotic Arm - Open Loop Animation")

ax.grid()

# Arm links
arm_line, = ax.plot(
    [], [],
    "o-",
    linewidth=4,
    markersize=8
)

# End-effector trajectory
trajectory_line, = ax.plot(
    [], [],
    "--",
    linewidth=1.5,
    alpha=0.7
)

# Time display
time_text = ax.text(
    0.02, 0.95, "",
    transform=ax.transAxes
)

# --------------------------------
# 5. Initialize animation
# --------------------------------

def init():

    arm_line.set_data([], [])
    trajectory_line.set_data([], [])
    time_text.set_text("")

    return arm_line, trajectory_line, time_text


# --------------------------------
# 6. Update each frame
# --------------------------------

def update(frame):

    # Current joint positions
    current_x = [0, x1[frame], x2[frame]]
    current_y = [0, y1[frame], y2[frame]]

    # Update arm
    arm_line.set_data(current_x, current_y)

    # Show trajectory up to current frame
    trajectory_line.set_data(
        x2[:frame + 1],
        y2[:frame + 1]
    )

    time_text.set_text(
        f"Time: {t[frame]:.2f} s"
    )

    return arm_line, trajectory_line, time_text


# --------------------------------
# 7. Create animation
# --------------------------------

animation = FuncAnimation(
    fig,
    update,
    frames=len(t),
    init_func=init,
    interval=20,
    blit=True
)

# --------------------------------
# 8. Save animation
# --------------------------------

animation.save(
    "robotic_arm_animation.gif",
    writer=PillowWriter(fps=30)
)

print("Animation saved successfully!")
print("File: robotic_arm_animation.gif")

plt.show()
