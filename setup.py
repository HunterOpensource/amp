"""Installation script for the 'wbc_mjlab' python package."""

from setuptools import setup, find_packages

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    "mjlab==1.2.0",
    "mujoco-warp==3.8.1",
    "warp-lang==1.12.0",
    "scipy==1.17.0"
]

ROBOT_PACKAGE_DATA = [
    "LICENSE",
    "README.md",
    "xmls/*.xml",
    "xmls/*.urdf",
    "xmls/*.json",
    "xmls/meshes/*.STL",
    "xmls/meshes/*.msh",
]

# Installation operation
setup(
    name="wbc_mjlab",
    packages=find_packages(include=["src", "src.*"]),
    package_data={
        "src.assets.robots": [
            f"{robot}/{file}"
            for robot in ("hunter130_25dof", "hunter130_29dof")
            for file in ROBOT_PACKAGE_DATA
        ],
        "src.assets.robots.hunter130s": ROBOT_PACKAGE_DATA,
        "src.assets.robots.unitree_g1": ROBOT_PACKAGE_DATA + [
            "xmls/assets/*.STL",
            "xmls/assets/*.msh",
        ],
        "src.assets.motions": ["*/amp/*/*.npz"],
    },
    version="0.0.1",
    install_requires=INSTALL_REQUIRES,
)
