from __future__ import annotations
import argparse
from .core import relative_encoder_compute, pairwise_proxy, net_retirement_gain
from .data import available, load
from .reports import reproduce

def main(argv=None):
    p=argparse.ArgumentParser(prog="oblivion",description="OBLIVION reproducibility CLI")
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("reproduce",help="Regenerate all manuscript CSV tables and PDF figures")
    ls=sub.add_parser("list-data",help="List bundled executed result sets")
    sh=sub.add_parser("show",help="Print one bundled result set"); sh.add_argument("name",choices=available())
    cp=sub.add_parser("compute",help="Evaluate compute proxies"); cp.add_argument("--full",type=int,required=True); cp.add_argument("--active",type=int,required=True); cp.add_argument("--gate-macs",type=float,default=0)
    ng=sub.add_parser("net-gain",help="Evaluate the Verified Net Discharge gain"); ng.add_argument("--keep",type=float,required=True); ng.add_argument("--verify",type=float,required=True); ng.add_argument("--transform",type=float,required=True)
    a=p.parse_args(argv)
    if a.cmd=="reproduce":
        tables,figs=reproduce(); print(f"Generated {len(tables)} tables and {len(figs)} figures")
    elif a.cmd=="list-data":
        print("\n".join(available()))
    elif a.cmd=="show":
        print(load(a.name).to_string(index=False))
    elif a.cmd=="compute":
        print({"encoder_relative":relative_encoder_compute(a.full,a.active,gate_macs=a.gate_macs),"pairwise_relative":pairwise_proxy(a.full,a.active)})
    elif a.cmd=="net-gain":
        g=net_retirement_gain(a.keep,a.verify,a.transform); print({"net_gain":g,"retire_if_certified":g>0})

if __name__=="__main__": main()
