import numpy as np
from trajectory import desired_trajectory

test_times = [0, 1, 2, 3, 4, 5]

print("TRAJECTORY TEST")
print("=" * 60)

for t in test_times:

    q, q_dot, q_ddot = desired_trajectory(t)

    print(f"\nTime: {t} seconds")

    print("Position (degrees):",
          np.round(np.degrees(q), 3))

    print("Velocity (degrees/s):",
          np.round(np.degrees(q_dot), 3))

    print("Acceleration (degrees/s^2):",
          np.round(np.degrees(q_ddot), 3))
