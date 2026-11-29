"""Make `python -m pytest research_programme/tests` work from the repository root.

Reviewer finding F20 (REVIEWER_FINDINGS_2.md) observed that the paper's suite could only be
collected with the working directory set to `research_programme/`, because every test imports
`gd.*` and `gd` lives there. Running the documented command from the repository root therefore
failed with `ModuleNotFoundError: No module named 'gd'`, which is a defect: a suite that cannot be
run from the repository root is a suite most readers will never run.

This conftest inserts the directory that contains `gd/` into `sys.path`, so both of these work:

    python -m pytest research_programme/tests        # from the repository root
    cd research_programme && python -m pytest tests  # from the programme directory

Note the root `pytest.ini` sets `testpaths = tests` and a `pythonpath` for the unrelated CLI/GUI
suite. That is why the explicit path is needed from the root; `python -m pytest` alone collects
the other project, not this one.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)