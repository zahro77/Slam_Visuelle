"""Chaine complete : stereo -> odometrie visuelle -> fusion IMU (ESKF) -> evaluation + RViz.

  ros2 launch stereovision stereovision.launch.py                 # tout
  ros2 launch stereovision stereovision.launch.py fusion:=false   # stereo + VO seulement
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('stereovision')
    cfg = os.path.join(share, 'config')
    sim = {'use_sim_time': LaunchConfiguration('use_sim_time')}

    def node(exe, cond, params=()):
        return Node(package='stereovision', executable=exe, name=exe, output='screen',
                    parameters=list(params) + [sim], condition=IfCondition(LaunchConfiguration(cond)))

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('stereo', default_value='true'),
        DeclareLaunchArgument('odometry', default_value='true', description='odometrie visuelle stereo'),
        DeclareLaunchArgument('fusion', default_value='true', description='fusion IMU + VO (ESKF)'),
        DeclareLaunchArgument('evaluation', default_value='true', description='comparaison a la verite Isaac'),
        node('stereo_node', 'stereo', [os.path.join(cfg, 'stereo.yaml')]),
        node('visual_odometry_node', 'odometry', [os.path.join(cfg, 'visual_odometry.yaml')]),
        node('imu_odom_node', 'fusion', [os.path.join(cfg, 'imu_odom.yaml')]),
        node('trajectory_evaluator_node', 'evaluation'),
        Node(package='rviz2', executable='rviz2', name='rviz_stereovision', output='log',
             arguments=['-d', os.path.join(share, 'rviz', 'stereovision.rviz')], parameters=[sim],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
