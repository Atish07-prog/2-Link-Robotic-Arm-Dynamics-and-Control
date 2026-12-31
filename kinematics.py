
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------
# 1. ROBOT PARAMETERS
# -----------------------------------------

L1 = 1.0  # First link length (m)
L2 = 0.8  # Second link length (m)


# -----------------------------------------
# 2. FORWARD KINEMATICS
# -----------------------------------------

def forward_kinematics(theta1, theta2):

    # Convert degrees to radians
    theta1 = np.radians(theta1)
    theta2 = np.radians(theta2)

    # First joint position
    x1 = L1 * np.cos(theta1)
    y1 = L1 * np.sin(theta1)

    # End-effector position
    x2 = x1 + L2 * np.cos(theta1 + theta2)
    y2 = y1 + L2 * np.sin(theta1 + theta2)

    return x1, y1, x2, y2


# -----------------------------------------
# 3. INVERSE KINEMATICS
# -----------------------------------------

def inverse_kinematics(x, y):

    # Calculate distance from origin
    distance = np.sqrt(x**2 + y**2)

    # Check workspace reachability
    min_reach = abs(L1 - L2)
    max_reach = L1 + L2

    if distance < min_reach or distance > max_reach:
        raise ValueError("Target position is unreachable!")

    # Calculate cos(theta2)
    cos_theta2 = (
        x**2 + y**2 - L1**2 - L2**2
    ) / (2 * L1 * L2)

    # Numerical protection against floating-point errors
    cos_theta2 = np.clip(cos_theta2, -1.0, 1.0)

    # Two possible configurations
    theta2_up = np.arccos(cos_theta2)
    theta2_down = -np.arccos(cos_theta2)

    solutions = []

    for theta2 in [theta2_up, theta2_down]:

        theta1 = (
            np.arctan2(y, x)
            - np.arctan2(
                L2 * np.sin(theta2),
                L1 + L2 * np.cos(theta2)
            )
        )

        solutions.append(
            (np.degrees(theta1), np.degrees(theta2))
        )

    return solutions


# -----------------------------------------
# 4. VISUALIZATION
# -----------------------------------------

def plot_robot(theta1, theta2, title):

    x1, y1, x2, y2 = forward_kinematics(
        theta1, theta2
    )

    plt.figure(figsize=(7, 7))

    # Draw robot links
    plt.plot(
        [0, x1, x2],
        [0, y1, y2],
        'o-',
        linewidth=4,
        markersize=10
    )

    # Draw base
    plt.scatter(0, 0, color='red', s=100)

    # Workspace boundary
    circle = plt.Circle(
        (0, 0),
        L1 + L2,
        fill=False,
        linestyle='--',
        alpha=0.4
    )

    plt.gca().add_patch(circle)

    plt.xlim(-2, 2)
    plt.ylim(-2, 2)

    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.title(title)

    plt.grid(True)
    plt.axis('equal')

    plt.show()


# -----------------------------------------
# 5. MAIN PROGRAM
# -----------------------------------------

if __name__ == "__main__":

    # Desired end-effector position
    target_x = 1.0
    target_y = 1.0

    print("TARGET POSITION")
    print(f"X = {target_x} m")
    print(f"Y = {target_y} m")

    # Calculate inverse kinematics
    solutions = inverse_kinematics(
        target_x,
        target_y
    )

    for i, (theta1, theta2) in enumerate(
        solutions, start=1
    ):

        print(f"\nConfiguration {i}")
        print(f"Theta 1 = {theta1:.3f} degrees")
        print(f"Theta 2 = {theta2:.3f} degrees")

        # Verify using forward kinematics
        x1, y1, x2, y2 = forward_kinematics(
            theta1, theta2
        )

        print(
            f"Verified X = {x2:.4f} m, "
            f"Y = {y2:.4f} m"
        )

        plot_robot(
            theta1,
            theta2,
            f"Configuration {i}"
        )
