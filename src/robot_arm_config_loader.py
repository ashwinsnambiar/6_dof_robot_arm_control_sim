import yaml
from src.robot_arm import DHParameter, JointLimits, RobotArm

def load_robot_arm_from_yaml(yaml_path):
    """
    Loads robot arm DH parameters and joint limits from a YAML file.
    Returns:
        RobotArm instance
    """
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)

    dh_params = [
        DHParameter(**dh) for dh in config['dh_parameters']
    ]
    joint_limits = [
        JointLimits(**jl) for jl in config['joint_limits']
    ]
    return RobotArm(dh_params, joint_limits)