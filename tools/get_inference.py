"""Download only what inference needs from the private HF dataset, into place.

`tools/hf_data.py pull` fetches everything (~24 GB: datasets, every sweep).
Running the model needs far less:

    always       checkpoint/CleanerS_ckpt.pth   the trained model          273 MB
                 checkpoint/mit_b2.pth          backbone the cfg loads      99 MB
    --bag ROOM   captures/ROOM/scan/scan.bag    a recorded sweep, to replay
                                                without a D455            1.3-2.2 GB

Each file lands where the commands in SETUP.md / USEFUL_COMMANDS.md expect it,
relative to this repo, so nothing has to be moved afterwards. A file that is
already there with the size HF has is skipped, so a dropped connection is
fixed by running it again.

    python3 tools/get_inference.py                   # checkpoints only
    python3 tools/get_inference.py --bag room07      # + one sweep to replay
    python3 tools/get_inference.py --bag all         # + every sweep
    python3 tools/get_inference.py --dry-run         # list, download nothing

Needs huggingface_hub >= 1.0 and `hf auth login` once (a read token is enough).
Runs in any python >= 3.9, not the CleanerS py3.7 env.
"""
import argparse
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HF = 'adrianle2004/cleaners-data'
CHECKPOINTS = ['checkpoint/CleanerS_ckpt.pth', 'checkpoint/mit_b2.pth']


def gb(n):
    return '%.2f GB' % (n / 1e9)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--bag', action='append', default=[], metavar='ROOM',
                   help="also fetch captures/ROOM/scan/scan.bag (repeatable; 'all' for every room)")
    p.add_argument('--repo', default=os.environ.get('CLEANERS_HF_REPO', DEFAULT_HF),
                   help='HF dataset repo (default $CLEANERS_HF_REPO or %s)' % DEFAULT_HF)
    p.add_argument('--dest', default=REPO,
                   help='the CleanerS checkout to fill (default: the one holding this script)')
    p.add_argument('--dry-run', action='store_true', help='list what would download, fetch nothing')
    args = p.parse_args()

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        sys.exit('needs huggingface_hub: `pip install huggingface_hub` in a python >= 3.9 '
                 '(say python3, not the CleanerS env)')

    api = HfApi()
    sizes = {f.path: f.size for f in api.list_repo_tree(args.repo, repo_type='dataset',
                                                        path_in_repo='repo', recursive=True)
             if getattr(f, 'size', None) is not None}
    rooms = sorted({p.split('/')[2] for p in sizes if p.endswith('/scan/scan.bag')})

    want = list(CHECKPOINTS)
    bags = rooms if 'all' in args.bag else args.bag
    for r in bags:
        if r not in rooms:
            sys.exit('no sweep for %r on HF; rooms with one: %s' % (r, ', '.join(rooms)))
        want.append('captures/%s/scan/scan.bag' % r)

    todo = []
    for rel in want:
        size = sizes.get('repo/' + rel)
        if size is None:
            sys.exit('%s is not on %s' % (rel, args.repo))
        dst = os.path.join(args.dest, rel)
        have = os.path.exists(dst) and os.path.getsize(dst) == size
        print('  %-9s %-40s %s' % ('have' if have else gb(size), rel,
                                   '' if have else '-> ' + os.path.relpath(dst)))
        if not have:
            todo.append((rel, dst))
    print('to download: %d files, %s' % (len(todo), gb(sum(sizes['repo/' + r] for r, _ in todo))))
    if args.dry_run or not todo:
        return

    tmp = os.path.join(args.dest, '.hf_tmp')
    try:
        for rel, dst in todo:
            print(rel)
            got = hf_hub_download(args.repo, 'repo/' + rel, repo_type='dataset', local_dir=tmp)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(got, dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('done. Run it: SETUP.md section 6 (a D455 or a .bag). The NYU check in '
          'section 4 needs the full `tools/hf_data.py pull` instead.')


if __name__ == '__main__':
    main()
