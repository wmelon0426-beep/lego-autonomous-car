from setuptools import setup

setup(
    name='marker_drive',
    version='0.1.0',
    packages=['marker_drive'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/marker_drive']),
        ('share/marker_drive', ['package.xml']),
        ('share/marker_drive/launch', ['launch/mission.launch.py']),
        ('share/marker_drive/rviz', ['rviz/map.rviz']),
    ],
    install_requires=['setuptools'],
    maintainer='jetson',
    maintainer_email='jetson@example.com',
    description='Lane and marker driving',
    license='MIT',
    entry_points={'console_scripts': [
        'vision_node = marker_drive.vision_node:main',
        'drive_node = marker_drive.drive_node:main',
        'map_node = marker_drive.map_node:main',
        'llm_node = marker_drive.llm_node:main',
    ]},
)
