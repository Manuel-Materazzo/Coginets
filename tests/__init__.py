import atexit
import os
import shutil
import tempfile

# for runners that don't load conftest.py (python -m unittest, IDEs): never write into <repo>/target
if not os.environ.get('COGINETS_TARGET_DIR'):
    os.environ['COGINETS_TARGET_DIR'] = tempfile.mkdtemp(prefix='coginets-tests-')
    atexit.register(shutil.rmtree, os.environ['COGINETS_TARGET_DIR'], ignore_errors=True)
