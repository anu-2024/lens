import re
def _d(a,b):
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]
        for j,cb in enumerate(b,1): cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(ca!=cb)))
        prev=cur
    return prev[-1]
def cer(ref,hyp):
    ref=ref.strip(); hyp=hyp.strip()
    return (0 if not hyp else 1) if not ref else _d(ref,hyp)/len(ref)
def wer(ref,hyp):
    ref=re.findall(r"\\S+",ref.lower()); hyp=re.findall(r"\\S+",hyp.lower())
    return (0 if not hyp else 1) if not ref else _d(ref,hyp)/len(ref)
