# 2-Link Robotic Arm — Dynamics and Control

A Python-based simulation project focused on the mathematical modelling, trajectory planning, and control of a 2-link robotic manipulator.

The project progresses from basic kinematics and dynamic modelling to advanced control techniques, including PD, PID, gravity compensation, and Computed Torque Control (CTC). It also investigates controller performance under model uncertainties, friction, and external disturbances.

## Project Overview

The robotic arm consists of two rigid links connected by revolute joints and operates in a vertical plane.

### System Parameters

| Parameter | Link 1 | Link 2 |
|---|---:|---:|
| Length | 1.0 m | 0.8 m |
| Mass | 1.0 kg | 0.8 kg |
| Centre of mass | 0.5 m | 0.4 m |

**Other parameters:**
- Gravitational acceleration: 9.81 m/s²
- Number of joints: 2
- Joint type: Revolute
- Operating plane: Vertical
- Links: Uniform rigid bodies

## Project Demonstration

The following animation shows the simulated 2-link robotic manipulator. (uncontrolled)

![Robotic Arm Animation](robotic_arm_animation.gif)

## Implemented Concepts

### 1. Kinematics

Implemented the geometric modelling of the 2-link robotic manipulator.

- Forward Kinematics
- Inverse Kinematics
- End-effector position calculation
- Multiple inverse-kinematics solutions
- Reachable workspace analysis

The end-effector position is calculated using:

```text
x = L1*cos(q1) + L2*cos(q1 + q2)

y = L1*sin(q1) + L2*sin(q1 + q2)
```

Where:
- L1, L2: Link lengths
- q1, q2: Joint angles
- x, y: End-effector coordinates

### 2. Jacobian Analysis

Implemented the manipulator Jacobian to study the relationship between joint velocities and end-effector velocities.

- Jacobian matrix derivation
- Joint velocity to Cartesian velocity mapping
- Singularity analysis
- Determinant-based singularity detection

The velocity relationship is:

```text
[X_dot]       [q1_dot]
       = J(q) *
[Y_dot]       [q2_dot]
```

The determinant of the Jacobian is:

```text
det(J) = L1 * L2 * sin(q2)
```

Singularities occur when:

```text
q2 = 0 degrees or 180 degrees
```

### 3. Dynamic Modelling

Implemented the nonlinear equations of motion of the robotic manipulator.

The governing equation is:

```text
M(q) * q_ddot + C(q, q_dot) * q_dot + G(q) = tau
```

Where:

- M(q): Mass matrix
- C(q, q_dot): Coriolis and centrifugal effects matrix
- G(q): Gravitational torque vector
- tau: Applied joint torque vector
- q: Joint position vector
- q_dot: Joint velocity vector
- q_ddot: Joint acceleration vector

Implemented:
- Mass matrix calculation
- Coriolis and centrifugal matrix
- Gravity vector
- Forward dynamics
- Inverse dynamics

### 4. Model Validation

Performed several tests to verify the consistency of the dynamic model.

- Mass matrix eigenvalue analysis
- Forward and inverse dynamics consistency checks
- Gravity compensation testing
- Kinetic and potential energy calculations
- Energy conservation validation

The total mechanical energy is:

```text
E = T + V
```

Where:
- T: Kinetic energy
- V: Potential energy

Energy conservation was tested in an unforced simulation, with negligible numerical energy drift.

### 5. Open-Loop Simulation

Simulated the robotic manipulator under applied joint torques without feedback control.

Studied:
- Joint position evolution
- Joint velocity and acceleration
- Natural system response
- Effect of applied torques on manipulator motion

### 6. Joint-Space Control

Implemented and compared two feedback control techniques.

**PD Control**

```text
tau = Kp * (q_desired - q)
      + Kd * (q_dot_desired - q_dot)
```

**PID Control**

```text
tau = Kp * e + Kd * e_dot + Ki * integral(e)
```

Investigated:
- Position tracking
- Steady-state error
- Integral action
- PD vs PID performance comparison

### 7. Trajectory Planning and Tracking

Implemented cubic polynomial trajectory generation to produce smooth joint-space motion between initial and final configurations.

The trajectory is generated using:

```text
s = t / T

q_desired = q_initial
            + (q_final - q_initial)
            * (3*s^2 - 2*s^3)
```

Desired velocity and acceleration profiles were also calculated.

Studied trajectory tracking using:
- PD control
- PD control with gravity compensation

Gravity compensation significantly improved tracking performance by accounting for gravitational torques acting on the links.

### 8. Computed Torque Control (CTC)

Implemented model-based nonlinear control using the dynamic equations of the robotic manipulator.

First, the desired acceleration command is calculated:

```text
v = q_ddot_desired
    + Kd * (q_dot_desired - q_dot)
    + Kp * (q_desired - q)
```

The required joint torque is then calculated:

```text
tau = M(q) * v
      + C(q, q_dot) * q_dot
      + G(q)
```

Where:
- Kp: Proportional gain matrix
- Kd: Derivative gain matrix
- q_desired: Desired joint position
- q_dot_desired: Desired joint velocity
- q_ddot_desired: Desired joint acceleration

The controller compensates for the nonlinear manipulator dynamics and improves trajectory tracking.

Under ideal model assumptions, the controller achieved near-zero trajectory tracking error.

### 9. Robustness Analysis

Investigated the performance of Computed Torque Control under non-ideal operating conditions.

Three experiments were conducted:

**Experiment 1: Mass and Inertia Mismatch**

The controller was provided with incorrect mass and inertia estimates to investigate sensitivity to model parameter uncertainty.

**Experiment 2: Unmodelled Joint Friction**

Viscous joint friction was introduced into the actual plant while the controller remained unaware of it.

The friction torque was modelled as:

```text
tau_friction = B * q_dot
```

Where B is the joint friction coefficient matrix.

**Experiment 3: External Disturbance**

External disturbance torques were applied to the manipulator to investigate tracking errors and recovery behaviour.

### Robustness Results

The following table shows the RMS trajectory tracking errors obtained in the three experiments.

| Experiment | Joint 1 RMS Error | Joint 2 RMS Error |
|---|---:|---:|
| Mass mismatch | 0.4530° | 0.8807° |
| Unmodelled friction | 0.0749° | 0.3618° |
| External disturbance | 1.4711° | 6.4467° |

These results correspond to the specific simulation parameters and disturbance profiles used in the experiments.

## Technologies Used

- Python
- NumPy
- SciPy
- Matplotlib

## Project Structure

```text
2-Link-Robotic-Arm-Control/
│
├── arm_animation.py
├── compare_pd_pid.py
├── computed_torque_control.py
├── computed_torque_friction.py
├── computed_torque_robustness.py
├── computed_torque_disturbance.py
├── dynamics.py
├── energy_validation.py
├── jacobian.py
├── joint_pd_control.py
├── joint_pid_control.py
├── kinematics.py
├── open_loop.py
├── test_trajectory.py
├── trajectory.py
├── trajectory_tracking.py
├── trajectory_tracking_gravity.py
│
├── robotic_arm_animation.gif
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
```

### 2. Navigate into the project directory

```bash
cd 2-Link-Robotic-Arm-Control
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the simulations

For example:

```bash
python kinematics.py
python dynamics.py
python joint_pd_control.py
python joint_pid_control.py
python computed_torque_control.py
```

Other scripts can be executed independently to reproduce their respective experiments.

## Assumptions and Limitations

- Links are modelled as uniform rigid bodies.
- Joint friction is neglected in the nominal dynamic model.
- Joint actuators are assumed ideal.
- Structural flexibility and link deformation are ignored.
- No collision detection or contact dynamics are included.
- Sensor noise and actuator saturation are not included in the nominal simulations.

The results are based on numerical simulation and do not represent physical hardware testing.

## Future Improvements

- Integral action in Computed Torque Control
- Persistent disturbance rejection
- Quintic trajectory generation
- Actuator torque and velocity constraints
- Parameter estimation and adaptive control
- Hardware implementation

## Author

Developed as a robotics and control systems learning project.
