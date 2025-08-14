# 6-DOF Robot Arm Cartesian Motion Control

This project implements a Python-based control system for a stationary 6-axis (6-DOF) robot arm.
The goal is to enable the robot arm to move its end-effector smoothly in 3D space, allowing both position and orientation control (Cartesian motion).
The system supports user input for target poses, trajectory generation, and execution of movement sequences. 

Key features:
- Robot arm setup with joint limits and kinematics (forward/inverse)
- User input for Cartesian target pose (x, y, z, roll, pitch, yaw)
- Smooth trajectory generation (linear interpolation)
- Execution and visualization of movement steps