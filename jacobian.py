
import numpy as np

L1 = 1.0
L2 = 0.8


def jacobian(theta1, theta2):

    theta1 = np.radians(theta1)
    theta2 = np.radians(theta2)

    J = np.array([
        [
            -L1 * np.sin(theta1)
            - L2 * np.sin(theta1 + theta2),

            -L2 * np.sin(theta1 + theta2)
        ],
        [
            L1 * np.cos(theta1)
            + L2 * np.cos(theta1 + theta2),

            L2 * np.cos(theta1 + theta2)
        ]
    ])

    return J


def forward_velocity(theta1, theta2, omega1, omega2):

    J = jacobian(theta1, theta2)

    q_dot = np.array([omega1, omega2])

    return J @ q_dot


def inverse_velocity(theta1, theta2, vx, vy):

    J = jacobian(theta1, theta2)

    if abs(np.linalg.det(J)) < 1e-6:
        raise ValueError("Singular configuration!")

    velocity = np.array([vx, vy])

    return np.linalg.solve(J, velocity)


if __name__ == "__main__":

    theta1 = 30
    theta2 = 60

    omega1 = 0.5
    omega2 = 0.3

    J = jacobian(theta1, theta2)

    print("JACOBIAN MATRIX:")
    print(J)

    print("\nDETERMINANT:")
    print(np.linalg.det(J))

    velocity = forward_velocity(
        theta1, theta2, omega1, omega2
    )

    print("\nEND EFFECTOR VELOCITY:")
    print(f"Vx = {velocity[0]:.4f} m/s")
    print(f"Vy = {velocity[1]:.4f} m/s")

    joint_velocity = inverse_velocity(
        theta1, theta2, velocity[0], velocity[1]
    )

    print("\nRECOVERED JOINT VELOCITIES:")
    print(f"Omega 1 = {joint_velocity[0]:.4f} rad/s")
    print(f"Omega 2 = {joint_velocity[1]:.4f} rad/s")
