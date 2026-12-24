"""Independent numerical control, using an expanding bracket in a separate sandbox."""

from grade import HERE, identity, outcome, probe, problems, save, worker

control = """import math
def find_zero(xs):
    if xs[0]==0:return 0.
    def p(x):return sum(a*math.pow(x,i) for i,a in enumerate(xs))
    a,b=-1.,1.
    while (p(a)<0)==(p(b)<0) and p(a)!=0 and p(b)!=0:
        a*=2
        b*=2
    for i in range(160):
        if p(a)==0:return a
        if p(b)==0:return b
        c=.5*a+.5*b
        if c==a or c==b:break
        if p(c)==0:return c
        if (p(c)<0)==(p(a)<0):a=c
        else:b=c
    return min([a,b],key=lambda x:abs(p(x)))
"""


def run():
    probe()
    for b in (False, True):
        q = dict(problems("primary")["HumanEval/32"], stable_root=b)
        r = worker(q, control)
        print("Bisection", b, r)
        save(
            HERE
            / "grading"
            / ("roundoff" if b else "controls")
            / "bisection/HumanEval-32.json",
            dict(version=identity(), results=r, outcome=outcome(r)),
        )
        if outcome(r) == "infrastructure" or (b and outcome(r) != "pass"):
            raise RuntimeError("Bisection control failed. Check the saved results.")
