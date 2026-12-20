# Messages-only copy of franka_msgs (multipanda_ros2's, via ~/rwr_system/third_party/franka_msgs): just what the
# station GUI reads from the Franka controller (/paco/franka_robot_state_broadcaster/robot_state). The field layout
# must match the NUC's franka_msgs. Build: `pixi run -e station build-msgs` (from packages/deploy).
cmake_minimum_required(VERSION 3.15)
project(franka_msgs)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/FrankaState.msg"
  "msg/Errors.msg"
  DEPENDENCIES std_msgs
)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
