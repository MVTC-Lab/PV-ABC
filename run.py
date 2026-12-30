"""PV-ABC reproduction commands. Run from the repository root."""
import argparse
import runpy

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    commands.add_parser("verify",help="audit exported paired scores, Python standard library only")
    commands.add_parser("replay",help="replay the 96-lead paper example with NumPy")
    import sys
    if len(sys.argv)>1 and sys.argv[1] in ('verify','replay'):
        a=parser.parse_args()
        runpy.run_module("utils.verify_scores" if a.command=='verify' else "exp.figure_case",run_name='__main__')
        return
    from exp.paper import MODELS,HORIZONS,PERIODS
    for task,description in [('score','recompute the PV table from raw forecasts and station data'),
                             ('infer','run the original backbone checkpoints and PV-ABC'),
                             ('refit','reconstruct the fitted A, B and C coefficients'),
                             ('train','retrain backbones and evaluate with the frozen calibrator')]:
        q=commands.add_parser(task,help=description)
        q.add_argument('--root',default='local_data')
        q.add_argument('--assets',default='artifacts')
        q.add_argument('--out',default='runs/'+task)
        q.add_argument('--sites',nargs='+',choices=PERIODS,default=['SAT'] if task=='train' else PERIODS)
        if task!='refit':
            q.add_argument('--horizons',nargs='+',type=int,choices=HORIZONS,default=[16] if task=='train' else HORIZONS)
            q.add_argument('--models',nargs='+',choices=MODELS,default=['DLinear'] if task=='train' else MODELS)
            q.add_argument('--threads',type=int,default=2)
        if task in ('train','infer'):q.add_argument('--device',default='cpu')
        if task in ('score','infer'):
            q.add_argument('--profiles',action='store_true',help="save per-origin predictions, requires extra disk space")
            q.add_argument('--tolerance',type=float,help="maximum allowed absolute metric difference")
        if task=='train':q.add_argument('--epochs',type=int,help="override the original epoch limit for a quick test")
    args=parser.parse_args()
    for k in ['sites','models','horizons']:
        v=getattr(args,k,[])
        if len(set(v))!=len(v):parser.error(f"Duplicates in --{k}")
    for k in ['threads','epochs','tolerance']:
        if getattr(args,k,None) is not None and not 0<getattr(args,k)<float("inf"):parser.error(f"Invalid --{k}")
    if args.command=="refit":
        from exp.calibration import check as run
    elif args.command=='train':
        from exp.training import run
    else:
        from exp.paper import run
    run(args)

if __name__=="__main__":main()
