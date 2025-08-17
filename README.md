# 6-DOF Robot Arm Cartesian Motion Control

## Project Overview

This project implements a Python-based control system for a stationary 6-axis (6-DOF) robot arm.
The goal is to enable the robot arm to move its end-effector smoothly in 3D space, allowing both position and orientation control (Cartesian motion).
The system supports user input for target poses, trajectory generation, and execution of movement sequences. 

## Features

- [x] Robot arm setup with joint limits
- [x] Inverse kinematics
- [x] User input for Cartesian target pose (x, y, z, roll, pitch, yaw)
- [x] Trajectory generation (linear interpolation & SLERP for orientation)
- [x] Motion planning with inverse kinematics for each trajectory step
- [x] Execution and visualization of movement steps
- [x] Obstacle avoidance
- [x] Pick-and-place scenario

## Robot Arm Setup

The robot arm is defined using Denavit-Hartenberg (DH) parameters, which specify the geometry and joint relationships for each axis.
Joint limits are enforced to ensure safe and realistic motion.
The robot configuration is loaded from a YAML file for flexibility and ease of modification. The setup process involves:

1. Defining DH parameters for each joint: theta, d, a, alpha
2. Setting joint limits (minimum and maximum angles) to prevent unsafe movements
3. Initializing the robot arm model with the specified parameters

When the robot is initialized, the approximate reachable workspace is calculated as a sphere centered at the base.
This involves sampling joint configurations to estimate the maximum reach, so it may take some time to load the robot initially.

Once the robot arm is configured, it can be controlled to move to desired poses while respecting the defined joint limits.

**Note: Here, the Puma 560 Classical was used for the sample DH parameters from https://tools.glowbuzzer.com/kinviz.**

## Inverse Kinematics

This project uses **numerical inverse kinematics**, specifically the **damped least squares (DLS)** method.
DLS is chosen for its improved numerical stability near singularities, as the damping factor acts as a regularization term to prevent large, unstable joint movements.
This makes the solver robust for a wide range of robot configurations without requiring special-case handling.

While **analytical inverse kinematics** can be faster and more precise for certain robot geometries, it typically requires hard-coding equations for each specific robot or using a URDF model with a solver like IKFast.
Numerical methods like DLS are more flexible and generalizable, making them suitable for this project where robot parameters are loaded from a YAML file.

**Advantages of Damped Least Squares:**
- Handles singularities and near-singular configurations gracefully
- Does not require explicit analytical solutions for each robot
- Easily adapts to different robot geometries

**Trade-offs:**
- May be slower than analytical methods for simple robots

For most general-purpose applications and custom robot arms, DLS provides a reliable and maintainable approach to inverse kinematics.

## Workspace Approximation and Reachability Checks

To efficiently check if a Cartesian target is potentially reachable, the robot's workspace is **approximated as a sphere** centered at the base.
This sphere is computed during initialization by sampling joint configurations and finding the maximum reach.

- The workspace radius is stored as `approx_workspace_radius` in the `RobotArm` class.
- Before attempting inverse kinematics or trajectory planning, the system performs a **preliminary check**: if the target position is outside this sphere, it is immediately rejected as unreachable.
- This fast check helps avoid unnecessary computation and user confusion for obviously unreachable targets.

**Note:**  
This check is a fast filter and does not guarantee reachability (joint limits, orientation, or collisions are not considered).
It is used to quickly reject impossible requests before more expensive calculations.

## Trajectory Generation and Motion Planning

Trajectory generation is performed using linear interpolation for position and SLERP (Spherical Linear Interpolation) for orientation.
SLERP ensures smooth and constant-speed rotation between poses, avoiding artifacts from simple linear interpolation.

**TrajectoryPlanner** class:
- Generates a Cartesian path between start and end poses.
- Interpolates position linearly.
- Interpolates orientation using SLERP for smooth rotation.
- Supports planning joint trajectories by applying inverse kinematics to each interpolated pose.

**TODO:**
- Implement advanced trajectory interpolation with quintic polynomial interpolation and velocity constraints.
- Add support for spline interpolation methods for smoother and more flexible path planning.
- Alternate trajectory if inverse kinematics doesn't converge.

## Motion Planning with RRT

For motion planning in joint space, this project uses the **Rapidly-exploring Random Tree (RRT)** algorithm.
RRT is well-suited for high-dimensional configuration spaces, such as a 6-DOF manipulator, because it efficiently explores the space using random sampling.
Even though RRT* is more optimal, the increased complexity did not seem to be that beneficial.
Starting from the initial configuration, RRT incrementally builds a tree by sampling random joint configurations and connecting them to the nearest existing node if the path is collision-free.

### Rationale

Although an initial approach using task space (or cartesian) trajectory planning was considered, joint space planning was chosen because:
- It simplifies collision checking for the entire robot.
- It is computationally faster, as inverse kinematics do not need to be computed at every step.

### Implementation Details

- **Distance Metric**: Weights can be applied to smoothen the motion genrated. TODO: Add it to demo.
- **Collision Detection**: Obstacles are modeled as spheres for collision detection. This reduces computation while maintaining reasonable accuracy for a stick-robot representation.
- **Goal Tolerance**: The algorithm stops when a node reaches near the goal configuration (within a defined tolerance).
- **Handling Unreachable Goals**: If the exact goal configuration is in collision or unreachable, the algorithm will attempt to find the closest valid configuration to the goal within the given tolerance.

**TODO:**
- Incorporate taking in cartesian start and goal poses and using inverse kinematics to perform the collision-free path planning in joint space.
- Add provision for incorporating more planners like RRT*, PRM, etc.., with the help of a common base planner class.
- Smoothen motion using weights with Distance metric

## Behavior Tree for Pick-and-Place

To structure the pick-and-place task, a Behavior Tree (BT) was introduced using the `py_trees` framework.
It provides a modular and extensible framework for sequencing and managing robot actions, making it easier to add more behaviors later too.
For simplicity, the current implementation keeps the tree structure straightforward.
Visualization and more advanced features of the BT is not yet proper.

**TODO:**
- Complete the visualisation
- Create a combination of the gripper and robot arm and make it more modular.

## How to Run the Demo

1. Install dependencies:
   ```bash
   pip3 install -r requirements.txt
   ```

2. Run the demo script:
   1. Visualise few different robot poses to check the forward kinematics
   ```bash
   python3 demo/demo_robot_arm.py
   ```

   2. Move the robot by inputing cartesian pose with inverse kinematics
   ```bash
   python3 demo/demo_ik_user_input.py
   ```
   - Example input:
      - [x, y, z , roll, pitch, yaw] = [0.2, -0.1, 0.5, 30, 60, -20] 

      - Also, use the output from the forward kinematics of the demo_robot_arms.py

   3. Demo of a 6 dof robot arm moving from start to goal catesian poses.
   ```bash
   python3 demo/demo_trajectory_planning.py
   ```
   - Example input:
      - Start : [0.4, 0.2, 0.4, 0, 0, 0]
      - Goal_1 : [0.2, 0.4, 0.4, 0, 0, 90]
      - Goal_2 : [-0.1, -0.4, -0.2, 0, 0, 0]

   4. Visualise a planar 6 dof robot arm at two positions with a sample obstacle
   ```bash
   python3 demo/demo_visualise_collision.py
   ```
   5. Collision-free motion planning demo with RRT planner
   ```bash
   python3 demo/demo_rrt_motion_planning.py
   ```
   - Note: It might generate collision in the start and goal pose, due to randomisation. 
   Currently to solve it, the rnd_seed parameter is set to 42. It can be removed to randomise again.

   6. Pick and place demo with behavior trees
   ```bash
   python3 demo/demo_pick_and_place_bt.py
   ```

**NOTE: Some of the demos are not polished enough to run in each and every try. There could be solutions not found for inverse kinematics and collision at start, due to the random generator.**

## How to Run Tests

Unit tests are provided using `pytest`. To run all tests:
```bash
pytest
```
This will execute all tests in the `tests/` directory and report results for kinematics and joint
