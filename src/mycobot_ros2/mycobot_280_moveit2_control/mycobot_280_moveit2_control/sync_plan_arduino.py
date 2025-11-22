import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
import os
import time
import math
import pymycobot
from packaging import version
from threading import Lock

GRIPPER_MIN_DEG = -40.0
GRIPPER_MAX_DEG = 9.0

def map_rad_to_1_100(rad):
    deg = math.degrees(rad)
    t = (deg - GRIPPER_MIN_DEG) / (GRIPPER_MAX_DEG - GRIPPER_MIN_DEG)
    t = max(0.0, min(1.0, t))

    return int(round(1 + t * (100 - 1)))

# min low version require
MIN_REQUIRE_VERSION = '3.6.6'

current_verison = pymycobot.__version__
print('current pymycobot library version: {}'.format(current_verison))
if version.parse(current_verison) < version.parse(MIN_REQUIRE_VERSION):
    raise RuntimeError('The version of pymycobot library must be greater than {} or higher. The current version is {}. Please upgrade the library version.'.format(MIN_REQUIRE_VERSION, current_verison))
else:
    print('pymycobot library version meets the requirements!')
    from pymycobot import MyCobot280

class Slider_Subscriber(Node):
    def __init__(self):
        super().__init__("control_sync_plan")
        self.declare_parameter('command_rate_hz', 50.0)
        command_rate = float(self.get_parameter('command_rate_hz').value)
        if command_rate <= 0.0:
            self.get_logger().warning("command_rate_hz must be > 0. Using 50Hz.")
            command_rate = 50.0
        self.command_period = 1.0 / command_rate

        # Prevent overlapping hardware commands when timer period is shorter than the
        # serial round-trip time.
        self._command_in_progress = False

        self.state_lock = Lock()
        self.latest_joint_positions = {}
        self.state_ready = False

        subscription_group = ReentrantCallbackGroup()
        self.subscription = self.create_subscription(
            JointState,
            "joint_states",
            self.listener_callback,
            1,
            callback_group=subscription_group
        )
        self.subscription

        self.robot_m5 = os.popen("ls /dev/ttyUSB0").readline()[:-1]
        self.robot_wio = os.popen("ls /dev/ttyACM*").readline()[:-1]
        if self.robot_m5:
            port = self.robot_m5
        else:
            port = self.robot_wio
        self.get_logger().info("port:%s, baud:%d" % (port, 1000000))
        self.mc = MyCobot280(port, 1000000)
        time.sleep(0.05)
        if self.mc.get_fresh_mode() == 0:
            self.mc.set_fresh_mode(1)
            time.sleep(0.05)

        self.rviz_order = [
            'link1_to_link2',
            'link2_to_link3',
            'link3_to_link4',
            'link4_to_link5',
            'link5_to_link6',
            'link6_to_link6_flange',
        ]

        self.gripper_order =[
            'gripper_controller'
        ]
        timer_group = MutuallyExclusiveCallbackGroup()
        self.command_timer = self.create_timer(
            self.command_period,
            self.send_commands,
            callback_group=timer_group
        )

    def listener_callback(self, msg):
        with self.state_lock:
            for name, position in zip(msg.name, msg.position):
                self.latest_joint_positions[name] = position
            self.state_ready = (
                all(joint in self.latest_joint_positions for joint in self.rviz_order) and
                all(gripper in self.latest_joint_positions for gripper in self.gripper_order)
            )

    def send_commands(self):
        if self._command_in_progress:
            return
        with self.state_lock:
            if not self.state_ready:
                return
            data_list = [
                round(math.degrees(self.latest_joint_positions[joint]), 3)
                for joint in self.rviz_order
            ]
            gripper_value = map_rad_to_1_100(self.latest_joint_positions[self.gripper_order[0]])
        self._command_in_progress = True
        try:
            print('data_list: {}'.format(data_list))
            self.mc.send_angles(data_list, 35)

            print('gripper_list: [{}]'.format(gripper_value))
            self.mc.set_gripper_value(gripper_value, 35)
        finally:
            self._command_in_progress = False


def main(args=None):
    rclpy.init(args=args)
    slider_subscriber = Slider_Subscriber()

    executor = MultiThreadedExecutor()
    executor.add_node(slider_subscriber)
    try:
        executor.spin()
    finally:
        executor.shutdown()
    slider_subscriber.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
