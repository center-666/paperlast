"""Frozen W5 direction recovery used by both rotation reference arms."""
import hashlib
import tempfile
from functools import lru_cache
from pathlib import Path
from types import FunctionType
import numpy as np
import frozen as w5

@lru_cache(None)
def length_scanner():
    # Identical floating-point comparisons and tie handling to the shipped kernel.
    source = (w5.HERE/"projection.c").read_text(encoding="utf-8-sig")
    for old,new in (("double best=0, size_bound=0;","double best=0, size_bound=0; int length=0;"),
                    ("if(score>best) best=score;","if(score>best) {best=score; length=width-j;}"),
                    ("*edges+e]=best;","*edges+e]=length;")):
        assert source.count(old)==1
        source=source.replace(old,new)
    folder = Path(tempfile.gettempdir()) / ("w5_length_"+hashlib.sha256(source.encode()).hexdigest()[:12])
    folder.mkdir(exist_ok=True)
    file = folder/"projection.c"
    if not file.exists():
        file.write_text(source,encoding="utf8")
    assert file.read_text(encoding="utf8")==source
    loader = w5.kernel.__wrapped__
    kernel = lru_cache(None)(FunctionType(loader.__code__,{**loader.__globals__,"HERE":folder}))
    fn = w5.matched
    return FunctionType(fn.__code__,{**fn.__globals__,"kernel":kernel},argdefs=fn.__defaults__)


def direction_data(x, minimum):
    # Precompute only complete previous-data fits that could trigger in either arm.
    # Selection at this point disregards current score: a gap can newly protect it.
    valid = np.zeros_like(x["raw"],bool)
    m = np.zeros_like(x["raw"],np.int8)
    bhat = np.zeros_like(x["packets"])
    cov = np.zeros((*bhat.shape,2))
    p,t,e = np.nonzero(x["raw"][:,8:-1] > minimum)
    t += 9
    if len(p):
        lengths = length_scanner()(x["packets"],x["keys"],w5.ops).astype(np.int8)
        winner = lengths[p,t-1,e]
        for length in np.unique(winner):
            if length<2:
                continue
            sel = winner==length
            a,k,j = p[sel],t[sel],e[sel]
            ix = k[:,None]-8+np.arange(8)
            res,b,c,r,_ = w5.forecast(j,x["c"][a[:,None],ix,j[:,None]],x["c"][a,k,j],
                                       x["packets"][a[:,None],ix,j[:,None]],int(length))
            np.testing.assert_allclose(res,x["raw"][a,k-1,j],atol=2e-8,rtol=5e-8)
            m[a,k,j],valid[a,k,j],bhat[a,k,j],cov[a,k,j] = length,r==2,b,c
    return dict(m=m,valid=valid,bhat=bhat,cov=cov,rho=np.trace(cov,axis1=-2,axis2=-1)/np.trace(w5.R,axis1=-2,axis2=-1))
