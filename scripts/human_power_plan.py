"""Exact one-sided binomial planning for independent locked-test patient wins.

Success = prespecified patient loss improvement strictly exceeding the frozen margin.
Ties and insufficient gains are non-wins, not discarded. Planning assumptions
are hypothetical, not estimates from the uploaded feasibility sample.
"""
import argparse
import csv
import math
from pathlib import Path


def tail(n, k, p):
    return sum(math.comb(n, j) * p**j * (1-p)**(n-j)
               for j in range(k, n+1))


def plan(n, alpha, p):
    k = next((k for k in range(n+1) if tail(n, k, .5) <= alpha), n+1)
    return k, tail(n, k, .5), tail(n, k, p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alpha', type=float, default=.05)
    parser.add_argument('--out', type=Path, default=Path('power_plan.csv'))
    parser.add_argument('--max-patients', type=int, default=100)
    args = parser.parse_args()
    if not 0 < args.alpha < 1 or not 1 <= args.max_patients <= 200:
        parser.error('alpha must be in (0,1); max-patients must be 1..200')
    probs = (.65, .7, .75, .8, .85, .9)
    rows = []
    print(f'[design] alpha={args.alpha:g}, one-sided, independent test patients, null win probability <=0.5')
    for n in range(1, args.max_patients+1):
        k, size, _ = plan(n, args.alpha, .8)
        rows.append(dict(n=n, wins_required=k, achieved_size=size,
                         **{f'power_p{p:g}':plan(n,args.alpha,p)[2] for p in probs}))
    for p in probs:
        eligible = [r for r in rows if r[f'power_p{p:g}'] >= .8]
        if eligible:
            r=eligible[0]
            print(f'[power] hypothetical_win_probability={p:.2f}, first_n={r["n"]}, wins_required={r["wins_required"]}, exact_power={r[f"power_p{p:g}"]:.4f}')
        else:
            print(f'[power] hypothetical_win_probability={p:.2f}, no n in searched range reaches 80%')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f'[export] {args.out}: rows={len(rows)}, columns={len(rows[0])}')
    print('[warning] Exact power is discrete and not monotone at every n; check chosen n, not just first_n. No inference on human performance.')
if __name__ == '__main__':
    main()
