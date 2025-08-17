class Gripper:
    """
    Simple parallel gripper class.
    """
    def __init__(self):
        self.is_open = True

    def open(self):
        self.is_open = True
        print("Gripper opened.")

    def close(self):
        self.is_open = False
        print("Gripper closed.")
