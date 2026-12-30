"""Declare package metadata and dependency ranges for setuptools."""

from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import os
from pathlib import Path

from setuptools import setup, find_packages

install_requires = [
    'numpy>=1.20,<1.24',
    'torch>=1.13.1,<2.9',
    'scipy==1.6.0',
    'pandas>=1.4,<2',
    'tqdm>=4.48.2,<5',
    'colorlog==4.7.2',
    'colorama==0.4.4',
    'scikit-learn>=1.0,<1.7',
    'pyyaml>=6,<7',
    'tensorboard>=2.5,<3',
    'recbole==1.0.1',
]

setup_requires = []

extras_require = {
    'hyperopt': ['hyperopt>=0.2.4']
}

classifiers = ["Programming Language :: Python :: 3.9"]

# Readthedocs requires Sphinx extensions to be specified as part of
# install_requires in order to build properly.
on_rtd = os.environ.get('READTHEDOCS', None) == 'True'
if on_rtd:
    install_requires.extend(setup_requires)

setup(
    name='deepcarskit',
    license='MIT',
    version='3.0.0',
    description='A Deep Learning Based Context-Aware Recommendation Library',
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url='https://github.com/irecsys/DeepCARSKit',
    author='Yong Zheng',
    author_email='DeepCARSKit@Gmail.com',
    packages=find_packages(include=('deepcarskit', 'deepcarskit.*'),
                           exclude=('tests', 'tests.*', '*.tests', '*.tests.*')),
    include_package_data=True,
    python_requires=">=3.9,<3.10",
    install_requires=install_requires,
    setup_requires=setup_requires,
    extras_require=extras_require,
    zip_safe=False,
    classifiers=classifiers,
)
