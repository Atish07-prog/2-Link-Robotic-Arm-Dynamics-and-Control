
import numpy as np

# --------------------------------
# 1. Physical parameters
# --------------------------------

L1 = 1.0
L2 = 0.8

m1 = 1.0
m2 = 0.8

r1 = L1 / 2
r2 = L2 / 2

I1 = m1 * L1**2 / 12
I2 = m2 * L2**2 / 12

g = 9.81


# --------------------------------
# 2. Mass matrix
# --------------------------------

def mass_matrix(q):

    q1, q2 = q

    M11 = (
        I1 + I2 + m1 * r1**2
        + m2 * (
            L1**2 + r2**2
            + 2 * L1 * r2 * np.cos(q2)
        )
    )

    M12 = I2 + m2 * (
        r2**2 + L1 * r2 * np.cos(q2)
    )

    M21 = M12

    M22 = I2 + m2 * r2**2

    M = np.array([
        [M11, M12],
        [M21, M22]
    ])

    return M


# --------------------------------
# 3. Coriolis matrix
# --------------------------------

def coriolis_matrix(q, q_dot):

    q1, q2 = q
    dq1, dq2 = q_dot

    h = m2 * L1 * r2 * np.sin(q2)

    C = np.array([
        [-h * dq2, -h * (dq1 + dq2)],
        [h * dq1, 0]
    ])

    return C


# --------------------------------
# 4. Gravity vector
# --------------------------------

def gravity_vector(q):

    q1, q2 = q

    G1 = (
        (m1 * r1 + m2 * L1) * g * np.cos(q1)
        + m2 * g * r2 * np.cos(q1 + q2)
    )

    G2 = m2 * g * r2 * np.cos(q1 + q2)

    return np.array([G1, G2])


# --------------------------------
# 5. Forward dynamics
# --------------------------------

def forward_dynamics(q, q_dot, tau):

    M = mass_matrix(q)
    C = coriolis_matrix(q, q_dot)
    G = gravity_vector(q)

    q_ddot = np.linalg.solve(
        M, tau - C @ q_dot - G
    )

    return q_ddot


# --------------------------------
# 6. Inverse dynamics
# --------------------------------

def inverse_dynamics(q, q_dot, q_ddot):

    M = mass_matrix(q)
    C = coriolis_matrix(q, q_dot)
    G = gravity_vector(q)

    tau = M @ q_ddot + C @ q_dot + G

    return tau


# --------------------------------
# 7. Nonlinear state-space model
# --------------------------------

def state_derivative(t, X, tau):

    q = X[:2]
    q_dot = X[2:]

    q_ddot = forward_dynamics(q, q_dot, tau)

    return np.concatenate((q_dot, q_ddot))


# --------------------------------
# 8. Testing
# --------------------------------

if __name__ == "__main__":

    np.set_printoptions(precision=6, suppress=True)

    q = np.radians([30, 60])
    q_dot = np.array([0.5, 0.3])
    q_ddot = np.array([1.0, 0.5])

    print("MASS MATRIX:")
    print(mass_matrix(q))

    print("\nCORIOLIS MATRIX:")
    print(coriolis_matrix(q, q_dot))

    print("\nGRAVITY VECTOR:")
    print(gravity_vector(q))

    tau = inverse_dynamics(q, q_dot, q_ddot)

    print("\nREQUIRED JOINT TORQUES:")
    print(tau)

    recovered_acceleration = forward_dynamics(
        q, q_dot, tau
    )

    print("\nRECOVERED JOINT ACCELERATIONS:")
    print(recovered_acceleration)

    print("\nACCELERATION ERROR:")
    print(q_ddot - recovered_acceleration)

    print("\nGRAVITY COMPENSATION TEST:")

    stationary_velocity = np.zeros(2)
    holding_torque = gravity_vector(q)

    print("Holding torque:")
    print(holding_torque)

    print("Resulting acceleration:")
    print(forward_dynamics(
        q, stationary_velocity, holding_torque
    ))

    print("\nMASS MATRIX EIGENVALUES:")
    print(np.linalg.eigvalsh(mass_matrix(q)))
