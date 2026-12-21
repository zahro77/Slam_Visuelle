import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'stereovision'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zahreddine',
    maintainer_email='zahro77@users.noreply.github.com',
    description='Stereovision du SUV : calibration, disparite, profondeur, nuage de points, '
                'odometrie visuelle et fusion IMU',
    license='TODO: License declaration',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'calibration_node = stereovision.calibration_node:main',
            'stereo_node = stereovision.stereo_node:main',
            'visual_odometry_node = stereovision.visual_odometry_node:main',
            'imu_odom_node = stereovision.imu_odom_node:main',
            'trajectory_evaluator_node = stereovision.trajectory_evaluator_node:main',
        ],
    },
)
