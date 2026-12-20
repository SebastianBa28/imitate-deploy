"""Topic and service names between the robot nodes, the policy and the dashboard.

Arm topics keep the contract of the external Franka controller (as in rwr_system): it subscribes to
ARM_POSE_CMD and publishes ARM_POSE, both geometry_msgs/PoseStamped in frame ARM_FRAME.
"""

# hand (sensor_msgs/JointState, radians, names = hand.JOINT_NAMES)
HAND_STATE = "/right/hand/joint_states"
HAND_COMMAND = "/right/hand/command"
HAND_ESTOP = "/right/hand/estop"            # std_srvs/SetBool, true = release torque and disconnect
HAND_TORQUE = "/right/hand/set_torque"      # std_srvs/SetBool

# arm (geometry_msgs/PoseStamped)
ARM_POSE = "/right/arm/end_effector_pose"
ARM_POSE_CMD = "/right/arm/end_effector_pose_cmd"
ARM_FRAME = "world"
# arm joints (sensor_msgs/JointState, rad), published by the controller's joint_state_broadcaster (~30 Hz).
# Match by name: /paco/franka/joint_states has the same values in another order.
ARM_JOINT_STATE = "/paco/joint_states"
ARM_ROBOT_STATE = "/paco/franka_robot_state_broadcaster/robot_state"   # franka_msgs/FrankaState: robot_mode, errors
ARM_JOINT_NAMES = tuple(f"right_joint{i}" for i in range(1, 8))

# cameras: two Luxonis OAK-D Pro (deploy/nodes/oak_node.py). Same names as the in-scene recorder and its
# calibration (record_cams.py on the in-scene branch): without a configured MxId, the n-th name is the
# n-th connected OAK in MxId order.
CAMERAS = ("oak", "oak_1")


def camera_color(cam):
    return f"/{cam}/color/image_raw"       # sensor_msgs/Image rgb8


def camera_depth(cam):
    return f"/{cam}/depth/image_raw"       # sensor_msgs/Image 16UC1, mm, aligned to the colour image (0 = no depth)


def camera_info(cam):
    return f"/{cam}/color/camera_info"     # sensor_msgs/CameraInfo (latched), rational_polynomial distortion


# object tracker (deploy/nodes/tracker_node.py): live object points from both cameras, fused, robot base frame
OBJECT_POINTS = "/tracker/object_points"   # sensor_msgs/PointCloud2 in ARM_FRAME: fields x, y, z (float32, NaN =
                                           # not tracked now), obj_id (uint8); fixed slots per object (station.yaml
                                           # vision.n_points); stamp = capture time of the newest frame used
TRACKER_COMMAND = "/tracker/command"       # std_msgs/String: init (segment + start tracking) | stop
TRACKER_STATE = "/tracker/state"           # std_msgs/String, JSON, latched: idle|initializing|tracking|lost, message
TRACKER_METRICS = "/tracker/metrics"       # std_msgs/String, one JSON object per tracking tick (tracker_node.tick_metrics)

# policy
POLICY_ACTION_HAND = "/policy/action_hand"         # JointState: the policy's hand target, while previewing or running
POLICY_ACTION_ARM = "/policy/action_arm"           # PoseStamped: its flange target (after the workspace clip), same
POLICY_METRICS = "/policy/metrics"                 # std_msgs/String, JSON per tick (see policy_node.publish_metrics)
POLICY_STATE = "/policy/state"                     # std_msgs/String, JSON, latched (status, message, steps, ...)
POLICY_COMMAND = "/policy/command"                 # std_msgs/String: start|preview|stop|reset|home; result in POLICY_STATE
POLICY_DEBUG = "/policy/debug"                     # std_msgs/String, one JSON object per tick while running/previewing
                                                   # (policy_node.publish_debug: prediction, target, flange step)
