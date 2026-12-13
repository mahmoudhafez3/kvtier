"""Compare generated tokens/top-5 logprobs between correctness dumps (bench/correctness.py --dump).

    python scripts/compare_dumps.py A.json B.json     # compares run1 of A against run1 of B per prefix length
Used to put the restore-vs-recompute logprob difference next to the difference caused by merely changing the prefill chunking.
"""
import json, sys


def cmp(a, b, self_cmp=False):
    out = {}
    for n in sorted(set(a) & set(b), key=int):
        rb = "run2" if self_cmp else "run1"
        ta, tb = a[n]["run1"]["tokens"], b[n][rb]["tokens"]
        la, lb = a[n]["run1"]["logprobs"], b[n][rb]["logprobs"]
        d = max((abs(la[i][t] - lb[i][t]) for i in range(min(len(la), len(lb))) for t in la[i] if t in lb[i]), default=float("nan"))
        out[n] = (ta == tb, d)
    return out


if __name__ == "__main__":
    self_cmp = "--self" in sys.argv
    paths = [p for p in sys.argv[1:] if p != "--self"]
    A = json.load(open(paths[0]))
    B = A if self_cmp else json.load(open(paths[1]))
    for n, (same, d) in cmp(A, B, self_cmp).items():
        print(f"P={n:>6}  tokens_identical={int(same)}  max|dlogprob|={d:.5f}")
