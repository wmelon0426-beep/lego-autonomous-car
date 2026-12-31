import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    values = [('road', '20.0', float), ('front', '20.0', float), ('track', '12.0', float),
              ('look', '9.0', float), ('after', '0.0', float), ('turn_deg', '90.0', float), ('stop_at', '5.0', float),
             
              ('tile', '-1.0', float), ('start', '10.0', float)]
    p = {n: ParameterValue(LaunchConfiguration(n), value_type=t) for n, _, t in values}
    vision = Node(package='marker_drive', executable='vision_node', output='screen', emulate_tty=True,
                  parameters=[{k: p[k] for k in ('road', 'front')}])
    drive = Node(package='marker_drive', executable='drive_node', output='screen', emulate_tty=True,
                 parameters=[{k: p[k] for k in ('road', 'front', 'track', 'look', 'after', 'turn_deg', 'stop_at')}])
    # 지도 노드만 NumPy 1.26 을 씀 (ROS 지도 메시지가 NumPy 2 와 안 맞을 수 있어서). 폴더가 없으면 그냥 실행
    old_numpy = os.path.expanduser('~/yolo_np')
    env = {'PYTHONPATH': old_numpy + ':' + os.environ.get('PYTHONPATH', '')} if os.path.isdir(old_numpy) else {}
    mapper = Node(package='marker_drive', executable='map_node', output='screen', emulate_tty=True,
                  additional_env=env, parameters=[{k: p[k] for k in ('road', 'front', 'tile', 'start')}])
    llm = Node(package='marker_drive', executable='llm_node', output='screen', emulate_tty=True,
               parameters=[{'model': ParameterValue(LaunchConfiguration('model'), value_type=str),
                            'port': ParameterValue(LaunchConfiguration('port'), value_type=int)}])
    config = os.path.join(get_package_share_directory('marker_drive'), 'rviz', 'map.rviz')
    rviz = Node(package='rviz2', executable='rviz2', arguments=['-d', config],
                condition=IfCondition(LaunchConfiguration('rviz')))
    return LaunchDescription([DeclareLaunchArgument('rviz', default_value='false'), DeclareLaunchArgument('model', default_value=''),
                              DeclareLaunchArgument('port', default_value='8080')] + [
        DeclareLaunchArgument(n, default_value=d) for n, d, _ in values] + [
        vision, drive, mapper, llm, rviz,
        RegisterEventHandler(OnProcessExit(target_action=vision, on_exit=[EmitEvent(event=Shutdown())]))])
