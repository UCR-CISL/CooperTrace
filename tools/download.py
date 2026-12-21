"""Download CooperTrace checkpoints and configs from the Hugging Face model zoo.

Examples:
    python tools/download.py opv2v                    # one end-to-end model
    python tools/download.py opv2v cooperscene v2xseq # all three
    python tools/download.py training_chain/opv2v     # a folder of the model zoo
    python tools/download.py eval_files               # test info files and lane labels
    python tools/download.py all                      # the whole model zoo

Files land in ``checkpoints/`` (or ``--local-dir``) with the layout of the model zoo,
which is the layout the configs expect.
"""
import argparse
import sys

from huggingface_hub import HfApi, snapshot_download

REPO_ID = 'cisl-hf/CooperTrace'
# Downloaded with every request. The Hub counts downloads of this file.
COMMON = ['config.json']
DATASETS = ('opv2v', 'cooperscene', 'v2xseq')


def available(files):
    """Map each downloadable name to its file pattern in the repo."""
    names = {d: f'coopertrace_{d}/*' for d in DATASETS}
    for path in files:
        parts = path.split('/')
        for i in range(1, len(parts)):
            names.setdefault('/'.join(parts[:i]), '/'.join(parts[:i]) + '/*')
        if len(parts) > 1:
            names.setdefault(path, path)
    return names


def main():
    parser = argparse.ArgumentParser(
        description='Download CooperTrace checkpoints and configs.')
    parser.add_argument(
        'names', nargs='+',
        help="'opv2v', 'cooperscene', 'v2xseq', a folder or file of the "
             "model zoo, or 'all'")
    parser.add_argument(
        '--local-dir', default='checkpoints',
        help='destination directory (default: checkpoints)')
    parser.add_argument(
        '--revision', default='main', help='model zoo revision')
    args = parser.parse_args()

    files = HfApi().list_repo_files(REPO_ID, revision=args.revision)
    names = available(files)

    if 'all' in args.names:
        patterns = None  # everything
    else:
        unknown = [n for n in args.names if n.rstrip('/') not in names]
        if unknown:
            top = sorted({f.split('/')[0] for f in files if '/' in f})
            sys.exit(f"Unknown name(s): {', '.join(unknown)}\n"
                     f"Available: all, {', '.join(DATASETS)}, "
                     f"or a folder / file under: {', '.join(top)}")
        patterns = COMMON + [names[n.rstrip('/')] for n in args.names]

    path = snapshot_download(
        REPO_ID, revision=args.revision, local_dir=args.local_dir,
        allow_patterns=patterns)
    print(f'Downloaded to {path}')


if __name__ == '__main__':
    main()
