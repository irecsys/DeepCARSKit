"""Declare package metadata and dependency ranges for setuptools."""

from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import os
from pathlib import Path

from setuptools import setup, find_packages

install_requires = [
    line for line in Path(__file__).with_name("requirements.txt").read_text(encoding="utf-8").splitlines()
    if line and not line.startswith("#")
]

setup_requires = []

extras_require = {
    'hyperopt': ['hyperopt>=0.3.0']
}

classifiers = [f"Programming Language :: Python :: {v}" for v in ("3.11", "3.12", "3.13")]

# Readthedocs requires Sphinx extensions to be specified as part of
# install_requires in order to build properly.
on_rtd = os.environ.get('READTHEDOCS', None) == 'True'
if on_rtd:
    install_requires.extend(setup_requires)

setup(
    name='deepcarskit',
    license='MIT',
    version='3.2.0',
    description='A Deep Learning Based Context-Aware Recommendation Library',
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url='https://github.com/irecsys/DeepCARSKit',
    author='Yong Zheng',
    author_email='DeepCARSKit@Gmail.com',
    packages=find_packages(include=('deepcarskit', 'deepcarskit.*'),
                           exclude=('tests', 'tests.*', '*.tests', '*.tests.*')),
    include_package_data=True,
    python_requires=">=3.11,<3.14",
    install_requires=install_requires,
    setup_requires=setup_requires,
    extras_require=extras_require,
    zip_safe=False,
    classifiers=classifiers,
)
