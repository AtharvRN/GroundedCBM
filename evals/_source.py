"""Select the verified package tree instead of a previously installed copy."""
import importlib.util
from pathlib import Path
import sys


def use_source(root, package):
    root = Path(root).resolve()
    directory = root/package
    if not (directory/'__init__.py').is_file():
        raise ValueError(f'Missing staged package: {directory}')
    for name, module in tuple(sys.modules.items()):
        if name == package or name.startswith(package+'.'):
            origin = getattr(module, '__file__', None)
            if not origin or not Path(origin).resolve().is_relative_to(directory):
                raise ValueError(f'{name} already imported from another source; use a fresh process')
    sys.path.insert(0,str(root))
    spec = importlib.util.find_spec(package)
    if not spec or not spec.origin or Path(spec.origin).resolve() != directory/'__init__.py':
        raise ValueError(f'Cannot select verified {package} source at {directory}')
