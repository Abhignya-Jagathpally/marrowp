import argparse
from pathlib import Path
import yaml
from pilot import ImagePilot, ReviewAudit

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('pilot');a.add_argument('--config',required=True);a.add_argument('--manifest',required=True);a.add_argument('--backend',choices=['watershed','stardist'],default='watershed');a.add_argument('--out',required=True)
    b=sub.add_parser('review');b.add_argument('--pilot',required=True);b.add_argument('--review',required=True);b.add_argument('--manual',required=True);b.add_argument('--out',required=True)
    args=p.parse_args()
    if args.mode=='pilot': ImagePilot(yaml.safe_load(Path(args.config).read_text()),args.backend).run(args.manifest,args.out)
    else: ReviewAudit().run(args.pilot,args.review,args.manual,args.out)
if __name__=='__main__': main()
