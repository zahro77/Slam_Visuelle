import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'slam'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml') + glob('config/*.npz')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zahreddine',
    maintainer_email='zahro77@users.noreply.github.com',
    description='SLAM stereo du SUV inspire d\'ORB-SLAM3 : images-cles ORB, BA local, fermeture de boucle '
                '(sac de mots), optimisation de graphe de poses, carte 3D et grille d\'occupation',
    license='TODO: License declaration',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'slam_node = slam.slam_node:main',
            'train_vocabulary = slam.vocabulary:main',
        ],
    },
)
