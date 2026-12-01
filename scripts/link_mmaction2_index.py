"""Give an editable MMAction2 install the model index that its wheel would carry.

MMAction2 1.2.0 is installed from its repository in editable mode (``pip install -e``), because its PyPI wheel lacks
``mmaction/models/localizers/drn`` (that directory has no ``__init__.py``, so the wheel build leaves it out, and
``import mmaction.models`` then fails). An editable install, though, gets no model index: MMAction2's ``setup.py``
copies ``configs/`` and ``model-index.yml`` into ``mmaction/.mim/`` only when it builds a wheel or runs
``setup.py develop``. Without the index, a model cannot be built from its config name
(``build_split_model(<name>, package='mmaction', source='mim')``), and ``mim search mmaction2`` fails.

This script adds the two links that a develop install would leave behind, pointing at the repository's own files:

1. ``<repo>/mmaction/.mim/{configs,tools,model-index.yml,dataset-index.yml}`` -> the repository's files, as
   MMAction2's ``setup.py`` makes them for a develop install (where this library reads the index);
2. ``<site-packages>/mmaction2/.mim`` -> the directory above (where mim looks: it joins the install's location in
   site-packages with the distribution name). This directory holds nothing importable; a directory named
   ``mmaction`` there would shadow the editable package, so the distribution name is used.

Run it once after ``uv pip install --no-deps -e ../mmaction2``, with the same Python. It changes nothing for an
install that already has an index (a wheel or a develop install), and running it again is harmless.
"""
import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path

INDEX_FILES = ('configs', 'tools', 'model-index.yml', 'dataset-index.yml')


def _fail(message):
    sys.exit(f'link_mmaction2_index: {message}')


def main():
    try:
        dist = importlib.metadata.distribution('mmaction2')
    except importlib.metadata.PackageNotFoundError:
        _fail('mmaction2 is not installed in this Python environment.')
    spec = importlib.util.find_spec('mmaction')
    if spec is None or not spec.origin:
        _fail('mmaction2 is installed, but its package "mmaction" cannot be found.')
    package = Path(spec.origin).resolve().parent              # <repo>/mmaction for an editable install
    site = Path(dist.locate_file('')).resolve()               # the site-packages directory holding its metadata

    from mim.utils import get_installed_path
    if (Path(get_installed_path('mmaction2')) / '.mim' / 'model-index.yml').is_file():
        print(f'mmaction2 already has a model index where mim looks ({get_installed_path("mmaction2")}); nothing to do.')
        return

    repo = package.parent
    if not (repo / 'model-index.yml').is_file():
        _fail(f'{package} is not inside an MMAction2 repository ({repo / "model-index.yml"} is missing), and the '
              'install has no model index either; reinstall MMAction2 as the README says.')

    # 1. <repo>/mmaction/.mim, as MMAction2's setup.py makes it for a develop install (relative links)
    mim_dir = package / '.mim'
    mim_dir.mkdir(exist_ok=True)
    for name in INDEX_FILES:
        target, link = repo / name, mim_dir / name
        if not target.exists():
            continue
        if link.is_symlink() or link.exists():
            if link.resolve() != target.resolve():
                _fail(f'{link} exists and does not point at {target}; remove it and run this again.')
            continue
        os.symlink(os.path.relpath(target, mim_dir), link)

    # 2. <site-packages>/mmaction2/.mim, where mim's search looks
    holder = site / 'mmaction2'
    if holder.exists() and not holder.is_dir():
        _fail(f'{holder} exists and is not a directory.')
    holder.mkdir(exist_ok=True)
    link = holder / '.mim'
    if link.is_symlink() or link.exists():
        if link.resolve() != mim_dir.resolve():
            _fail(f'{link} exists and does not point at {mim_dir}; remove it and run this again.')
    else:
        os.symlink(mim_dir, link)

    found = Path(get_installed_path('mmaction2')) / '.mim' / 'model-index.yml'
    if not found.is_file():
        _fail(f'the links are in place, but mim still does not find the index (it looks at {found}).')
    print(f'Linked the model index of {repo}: {mim_dir} and {link}.')


if __name__ == '__main__':
    main()
