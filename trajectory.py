import numpy as np

q_initial = np.radians([30, 60])
q_final = np.radians([45, 30])

T = 5.0


def desired_trajectory(t):

    s = np.clip(t / T, 0.0, 1.0)

    # Desired joint positions
    q_desired = q_initial + (q_final - q_initial) * (
        3 * s**2 - 2 * s**3
    )

    # Desired joint velocities
    q_dot_desired = ((q_final - q_initial) / T) * (
        6 * s - 6 * s**2
    )

    # Desired joint accelerations
    q_ddot_desired = ((q_final - q_initial) / T**2) * (
        6 - 12 * s
    )

    # Outside the trajectory interval, the arm is stationary
    if t < 0 or t > T:
        q_dot_desired = np.zeros(2)
        q_ddot_desired = np.zeros(2)

    return q_desired, q_dot_desired, q_ddot_desired
