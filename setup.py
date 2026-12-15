import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

with open("requirements.txt", "r") as fh:
    install_requires = fh.read().splitlines()

setuptools.setup(
    name="rbnet",
    version="0.0.1",
    author="Robert Lieck",
    author_email="robert.lieck@durham.ac.uk",
    description="Python implementation of Recursive Bayesian Networks",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/robert-lieck/RBN",
    packages=setuptools.find_packages(exclude=['tests']),
    install_requires=install_requires,
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.12",  # oldest version tested in CI (.github/workflows/tests.yml)
)

