# 6-DOF Robot Arm Cartesian Motion Control

## Project Overview

This project implements a Python-based control system for a stationary 6-axis (6-DOF) robot arm.
The goal is to enable the robot arm to move its end-effector smoothly in 3D space, allowing both position and orientation control (Cartesian motion).
The system supports user input for target poses, trajectory generation, and execution of movement sequences. 

## Features

- [x] Robot arm setup with joint limits
- [ ] User input for Cartesian target pose (x, y, z, roll, pitch, yaw)
- [ ] Trajectory generation (linear interpolation)
- [ ] Inverse kinematics
- [ ] Execution and visualization of movement steps
- [ ] Obstacle avoidance
- [ ] Pick-and-place scenario

## Robot Arm Setup

The robot arm is defined using Denavit-Hartenberg (DH) parameters, which specify the geometry and joint relationships for each axis.
Joint limits are enforced to ensure safe and realistic motion.
The robot configuration is loaded from a YAML file for flexibility and ease of modification. The setup process involves:

1. Defining DH parameters for each joint: theta, d, a, alpha
2. Setting joint limits (minimum and maximum angles) to prevent unsafe movements
3. Initializing the robot arm model with the specified parameters

Once the robot arm is configured, it can be controlled to move to desired poses while respecting the defined joint limits.

## How to Run the Demo

1. Install dependencies:
   ```bash
   pip3 install -r requirements.txt
   ```

2. Run the demo script:
   ```bash
   python3 demo_robot_arm.py
   ```

This will load the robot configuration, visualize the default pose, and show example joint movements.

## How to Run Tests

Unit tests are provided using `pytest`. To run all tests:
```bash
pytest
```
This will execute all tests in the `tests/` directory and report results for kinematics and joint