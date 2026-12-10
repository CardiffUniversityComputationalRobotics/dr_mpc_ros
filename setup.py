from setuptools import find_packages, setup

package_name = "dr_mpc_ros"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="sasm",
    maintainer_email="sasilva1998@gmail.com",
    description="DR-MPC local planner wrapped for ROS 2 and social_nav_benchmark",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "dr_mpc_node = dr_mpc_ros.dr_mpc_node:main",
        ],
    },
)
