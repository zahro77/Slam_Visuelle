from setuptools import find_packages, setup

package_name = 'joystick_node'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zahreddine',
    maintainer_email='zahro77@users.noreply.github.com',
    description='Interface Qt de conduite du SUV (boite auto P/R/N/D/S) pour Isaac Sim via ROS 2 Ackermann',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'suv_drive_gui = joystick_node.suv_drive_gui:main',
        ],
    },
)
