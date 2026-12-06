"""v2 extraction: per-position HumanSL scalars (every profile), rank_3k trunk embeddings and a final-position
evaluation per game, one shard set per 2,000 games, resumable. See src/aicup/v2.py.

usage: extract_v2.py --games SPEC.parquet --profiles rank_3k,rank_9d --ply-step 3 --out DIR --workers 9
SPEC as for extract_likelihoods.py. The profile list must contain rank_3k (the embedding profile).

Torch and humansl.load are imported inside main(): spawn workers re-import this module.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from aicup import extract, v2  # noqa: E402  (light: no torch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', required=True)
    ap.add_argument('--profiles', required=True, help='comma separated; must include rank_3k')
    ap.add_argument('--ply-step', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--shard-size', type=int, default=v2.SHARD_SIZE)
    ap.add_argument('--batch-size', type=int, default=1024, help='positions per GPU forward')
    ap.add_argument('--batch-positions', type=int, default=2048, help='positions buffered per flush')
    ap.add_argument('--a-manifest', default=None, help="A's manifest.json: refuse unless same games spec and step")
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--no-amp', action='store_true', help='fp32 trunk (GPUs without fast fp16, e.g. a 1080 Ti)')
    a = ap.parse_args()
    profiles = a.profiles.split(',')
    extract.check_step(a.ply_step)
    v2._check_profiles(profiles)          # fail on bad names before loading the model
    if a.a_manifest:
        v2.check_a_manifest(a.a_manifest, a.games, a.ply_step)
    from aicup import humansl
    model = humansl.load(a.ckpt or humansl.CKPT, a.device)
    model.batch_size = a.batch_size
    if a.no_amp:
        model.amp = False
    v2.run(a.games, profiles, a.ply_step, a.out, model, workers=a.workers, shard_size=a.shard_size,
           batch_positions=a.batch_positions, a_manifest=a.a_manifest, log=lambda m: print(m, flush=True))


if __name__ == '__main__':
    main()
