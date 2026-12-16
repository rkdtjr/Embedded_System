"""Add mixed PIP poses and strong DIP bends from preprocessed training splits."""
from pathlib import Path
import yaml

root = Path('runs/simcc_pose')
src = root/'background_1215/data'
dst = (root/'bend_1215/data').resolve()
config = yaml.safe_load((src/'data.yaml').read_text())
config['path'] = str(dst)
for kind in ('images','labels'):
    target = dst/kind/'train'
    target.mkdir(parents=True,exist_ok=True)
    (dst/kind/'val').symlink_to((src/kind/'val').absolute(),target_is_directory=True)
    for file in (src/kind/'train').iterdir():
        (target/file.name).symlink_to(file.absolute())
    for name in (dst.parent/'selected.txt').read_text().splitlines():
        source = root/'aligned_1212/extra'/name.split('_')[0]/kind/'train'
        file = source/(name+('.jpg' if kind=='images' else '.txt'))
        (target/file.name).symlink_to(file.resolve(strict=True))
(dst/'data.yaml').write_text(yaml.safe_dump(config))
