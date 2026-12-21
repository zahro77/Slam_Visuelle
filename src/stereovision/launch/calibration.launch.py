"""Verification de la calibration stereo (YAML extrait du stage Isaac) contre camera_info et TF."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [
        DeclareLaunchArgument('calibration_file', default_value='',
                              description='YAML de calibration (vide : config/ du package)'),
        DeclareLaunchArgument('once', default_value='true', description='un rapport puis arret'),
        DeclareLaunchArgument('write_from_ros', default_value='false',
                              description='secours : ecrire la calibration depuis camera_info + TF'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
    ]
    node = Node(
        package='stereovision', executable='calibration_node', name='calibration_node', output='screen',
        parameters=[{
            'calibration_file': LaunchConfiguration('calibration_file'),
            'once': LaunchConfiguration('once'),
            'write_from_ros': LaunchConfiguration('write_from_ros'),
            'use_sim_time': LaunchConfiguration('use_sim_time'),
        }])
    return LaunchDescription(args + [node])
