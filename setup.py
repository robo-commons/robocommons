from pathlib import Path

from setuptools import setup, find_packages

ROOT = Path(__file__).parent

setup(
    name='robocommons',
    version='0.1.0',
    packages=find_packages(include=['robocommons', 'robocommons.*']),
    python_requires='>=3.10',
    include_package_data=True,
    license='MIT',
    zip_safe=False,
    description="RoboCommons: language-driven multi-framework task orchestration and verification for robot manipulation.",
    long_description=(ROOT / "README.md").read_text(),
    long_description_content_type="text/markdown",
    author='RoboCommons Contributors',
    url='https://github.com/robo-commons/robocommons',
    entry_points={
        "console_scripts": [
            "robocommons-author=robocommons.cli.author:main",
            "robocommons-search=robocommons.bank.search:main",
        ],
    },
    # Shared dependencies resolve together with the native framework's constraints.
    install_requires=[
        requirement
        for line in (ROOT / 'requirements.txt').read_text().splitlines()
        if (requirement := line.split(' #', 1)[0].strip())
        and not requirement.startswith('#')
    ],
    keywords=['Large Language Models', 'Simulation', 'Vision Language Grounding', 'Robotics', 'Manipulation'],
)
