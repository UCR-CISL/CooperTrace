"""Extract the detector weights from a tracker or jointly trained checkpoint (`BEVFusionMOTRTrack`).

Copies every `bevfusion.*` entry of the state dict, and of its `_metadata`, with the prefix removed. The result
loads into the detector config, for example to run the detection metric with `tools/test.py`. The metadata is
needed: the sparse convolutions read the layout version of their weights from it when a checkpoint is loaded.
Usage: python tools/extract_det_from_e2e.py --e2e <full_model.pth> --out <detector.pth>
"""
import argparse
from collections import OrderedDict

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e2e', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    ck = torch.load(args.e2e, map_location='cpu')
    sd = ck['state_dict'] if 'state_dict' in ck else ck
    P = 'bevfusion.'

    out_sd = OrderedDict((k[len(P):], v) for k, v in sd.items()
                         if k.startswith(P))
    if not out_sd:
        # no `bevfusion.` keys: already a detector checkpoint, its weights are saved unchanged
        assert any('pts_middle_encoder' in k for k in sd), (
            f'{args.e2e} has neither bevfusion.* keys nor a detector trunk')
        torch.save({'state_dict': sd, 'meta': ck.get('meta', {})}, args.out)
        print(f'[extract] {args.e2e} is already a standalone detector '
              f'({len(sd)} tensors) — passed through to {args.out}')
        return

    meta = getattr(sd, '_metadata', None)
    assert meta is not None, ('_metadata missing on the e2e checkpoint — '
                              'refusing to emit an unloadable detector')
    # rename the metadata entries like the weights; the detector's own entry becomes the root ''
    out_meta = OrderedDict()
    for k, v in meta.items():
        if k == 'bevfusion':
            out_meta[''] = v
        elif k.startswith(P):
            out_meta[k[len(P):]] = v
    out_sd._metadata = out_meta

    # sparse-encoder entries with version 2, the value its convolutions need at load time
    n_v2 = sum(1 for k, v in out_meta.items()
               if 'middle_encoder' in k and v.get('version') == 2)
    assert n_v2 > 0, ('no version=2 spconv metadata entries survived the '
                      'extraction — the sparse trunk would load as noise')

    torch.save({'state_dict': out_sd,
                'meta': {'extracted_from': args.e2e}}, args.out)

    # read the file back and check that the metadata was saved with the weights
    rt = torch.load(args.out, map_location='cpu')['state_dict']
    rt_meta = getattr(rt, '_metadata', None)
    assert rt_meta is not None and len(rt_meta) == len(out_meta), (
        '_metadata did not survive the save/load round-trip')
    assert sum(1 for k, v in rt_meta.items()
               if 'middle_encoder' in k and v.get('version') == 2) == n_v2
    print(f'[extract] {args.e2e} -> {args.out}: {len(out_sd)} detector '
          f'tensors, {len(out_meta)} metadata entries ({n_v2} spconv@v2), '
          f'round-trip OK')


if __name__ == '__main__':
    main()
