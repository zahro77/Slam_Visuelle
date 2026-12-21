"""SLAM complet : chaine stereovision (stereo -> VO -> fusion IMU) + slam_node + evaluation + RViz.

  ros2 launch slam slam.launch.py                  # tout
  ros2 launch slam slam.launch.py rviz:=false
  ros2 launch slam slam.launch.py stereovision:=false   # si la chaine stereovision tourne deja
Enregistrer la carte : ros2 service call /slam_node/save_map std_srvs/srv/Trigger
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('slam')
    sv_share = get_package_share_directory('stereovision')
    sim = {'use_sim_time': LaunchConfiguration('use_sim_time')}
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('stereovision', default_value='true',
                              description='lance stereo_node + visual_odometry_node + imu_odom_node'),
        DeclareLaunchArgument('evaluation', default_value='true',
                              description='comparaison a la verite Isaac (ligne verte) ; false : aucune verite'),
        # groupe a portee locale : rviz:=false / evaluation:=false ne doivent pas fuir vers ce fichier
        GroupAction(
            [IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(sv_share, 'launch', 'stereovision.launch.py')),
                launch_arguments={'use_sim_time': LaunchConfiguration('use_sim_time'), 'rviz': 'false',
                                  'evaluation': 'false'}.items())],
            scoped=True, condition=IfCondition(LaunchConfiguration('stereovision'))),
        Node(package='slam', executable='slam_node', name='slam_node', output='screen',
             parameters=[os.path.join(share, 'config', 'slam.yaml'), sim]),
        Node(package='stereovision', executable='trajectory_evaluator_node', name='trajectory_evaluator_node',
             output='screen', condition=IfCondition(LaunchConfiguration('evaluation')),
             # affichage dans le repere du SLAM (slam_map) : la verite est ramenee sur le depart du SLAM,
             # jamais l'inverse ; elle ne sert qu'a la comparaison (le SLAM ne la lit pas)
             parameters=[{'estimates': ['stereo:/stereo/odom', 'imu_stereo:/imu_stereo/odom', 'slam:/slam/odom'],
                          'display_frame': 'slam_map', 'display_anchor': 'slam'},
                         sim]),
        Node(package='rviz2', executable='rviz2', name='rviz_slam', output='log',
             arguments=['-d', os.path.join(share, 'rviz', 'slam.rviz')], parameters=[sim],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
