# Derived from Unitree Robotics unitree_sdk2_python, via GEAR-SONIC.
# Upstream license: BSD-3-Clause; see this dependency's LICENSE.
# Packaging modified by Archon Robotics; original notices are preserved.
# Copyright (c) 2026 Archon Robotics (modifications).
# Archon license: Apache-2.0; see LICENSE at repository root.

# S0 release: include namespace packages and bundled CRC libraries in wheels.
from pathlib import Path
from setuptools import setup, find_namespace_packages

readme = Path(__file__).with_name("README.md")

setup(name='unitree_sdk2py',
      version='1.0.1',
      author='UnitreeRobotics',
      author_email='unitree@unitree.com',
      long_description=readme.read_text(encoding="utf-8") if readme.is_file() else "Unitree robot SDK version 2 for Python.",
      long_description_content_type="text/markdown",
      license="BSD-3-Clause",
      packages=find_namespace_packages(include=['unitree_sdk2py','unitree_sdk2py.*']),
      package_data={'unitree_sdk2py.utils': ['lib/*.so']},
      description='Unitree robot sdk version 2 for python',
      project_urls={
            "Source Code": "https://github.com/unitreerobotics/unitree_sdk2_python",
      },
      python_requires='>=3.8',
      install_requires=[
            "cyclonedds==0.10.2",
            "numpy",
      ],
      # OpenCV is for video applications, not DDS/CRC or headless physics.
      extras_require={"video": ["opencv-python"]},
      )
