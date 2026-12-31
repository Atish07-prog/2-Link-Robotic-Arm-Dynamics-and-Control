import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from dynamics import (
    mass_matrix, state_derivative,
    m1, m2, r1, r2, L1, g
)

# --------------------------------
# 1. Initial conditions
# --------------------------------

q_initial = np.radians([30, 60])
q_dot_initial = np.array([0.0, 0.0])

X0 = np.concatenate((q_initial, q_dot_initial))

tau = np.array([0.0, 0.0])

t_eval = np.linspace(0, 10, 1001)

# --------------------------------
# 2. Open-loop simulation
# --------------------------------

solution = solve_ivp(
    state_derivative,
    (0, 10),
    X0,
    t_eval=t_eval,
    args=(tau,),
    rtol=1e-9,
    atol=1e-9
)

if not solution.success:
    raise RuntimeError(solution.message)

t = solution.t

# --------------------------------
# 3. Energy calculation functions
# --------------------------------

def kinetic_energy(q, q_dot):
    M = mass_matrix(q)
    return 0.5 * q_dot.T @ M @ q_dot


def potential_energy(q):
    q1, q2 = q

    V1 = m1 * g * r1 * np.sin(q1)

    V2 = m2 * g * (
        L1 * np.sin(q1)
        + r2 * np.sin(q1 + q2)
    )

    return V1 + V2


# --------------------------------
# 4. Calculate energy over time
# --------------------------------

T = np.zeros(len(t))
V = np.zeros(len(t))

for i in range(len(t)):

    q = solution.y[:2, i]
    q_dot = solution.y[2:, i]

    T[i] = kinetic_energy(q, q_dot)
    V[i] = potential_energy(q)

E = T + V

# --------------------------------
# 5. Energy drift calculation
# --------------------------------

energy_error = E - E[0]

max_error = np.max(np.abs(energy_error))

relative_error = (
    max_error / abs(E[0])
) * 100

# --------------------------------
# 6. Print results
# --------------------------------

print("ENERGY CONSERVATION VALIDATION")
print("=" * 50)

print(f"Initial kinetic energy:   {T[0]:.9f} J")
print(f"Initial potential energy: {V[0]:.9f} J")
print(f"Initial total energy:     {E[0]:.9f} J")

print(f"\nFinal total energy:       {E[-1]:.9f} J")
print(f"Maximum total energy:     {np.max(E):.9f} J")
print(f"Minimum total energy:     {np.min(E):.9f} J")

print(f"\nMaximum energy drift:     {max_error:.9e} J")
print(f"Relative energy drift:    {relative_error:.9e} %")

if relative_error < 0.001:
    print("\nENERGY CONSERVATION TEST: PASSED")
else:
    print("\nENERGY CONSERVATION TEST: FAILED")

# --------------------------------
# 7. Energy plots
# --------------------------------

plt.figure(figsize=(10, 5))

plt.plot(t, T, label="Kinetic Energy")
plt.plot(t, V, label="Potential Energy")
plt.plot(t, E, label="Total Energy", linestyle="--")

plt.xlabel("Time (s)")
plt.ylabel("Energy (J)")
plt.title("Mechanical Energy Conservation")
plt.legend()
plt.grid()
plt.tight_layout()

# --------------------------------
# 8. Energy drift plot
# --------------------------------

plt.figure(figsize=(10, 5))

plt.plot(t, energy_error)

plt.xlabel("Time (s)")
plt.ylabel("Energy Error (J)")
plt.title("Numerical Energy Drift")
plt.grid()
plt.tight_layout()

plt.show()