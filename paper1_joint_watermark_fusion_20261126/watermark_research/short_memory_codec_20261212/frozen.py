# Verbatim frozen W5 routines. Source hashes are in provenance.json.
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import ctypes as ct
import hashlib, os, shutil, subprocess, tempfile
import numpy as np
HERE=Path(__file__).resolve().parent/"inputs"
def physical_paths(model, count, seed):
    """Independent physical RNG, unaffected by watermark sampling decisions."""
    rng = np.random.default_rng(seed)
    x = np.empty((count, model.T, 2))
    x[:, 0] = rng.normal(size=(count, 2))
    for k in range(1, model.T):
        x[:, k] = x[:, k - 1] @ model.A.T + rng.normal(size=(count, 2))
    y = np.einsum('jmn,btn->btjm', model.H, x)
    y += rng.normal(size=y.shape) * np.sqrt(.5)
    return SimpleNamespace(x=x, y=y)


def sample_codes(uniforms, policy):
    """Use the frozen cyclic order of the three successor states for common draws."""
    successors = (np.arange(4)[:, None] + np.arange(1, 4)[None, :]) % 4
    cumulative = np.cumsum(
        np.take_along_axis(policy, successors[None, :, :], axis=2), axis=2
    )
    cumulative[:, :, -1] = 1.0
    codes = np.empty(uniforms.shape, dtype=np.uint8)
    codes[:, 0] = np.floor(4 * uniforms[:, 0]).astype(np.uint8)
    senders = np.arange(uniforms.shape[2])
    for step in range(1, uniforms.shape[1]):
        previous = codes[:, step - 1]
        boundaries = cumulative[senders, previous, :2]
        offset = np.sum(uniforms[:, step, :, None] >= boundaries, axis=-1)
        codes[:, step] = successors[previous, offset]
    return codes


@lru_cache(None)
def kernel():
    source = HERE / "projection.c"
    folder = Path(tempfile.gettempdir()) / ("paper1_projection_" + hashlib.sha256(source.read_bytes()).hexdigest()[:16])
    folder.mkdir(exist_ok=True)
    binary = folder / ("projection.dll" if os.name == "nt" else "projection.so")
    if not binary.exists():
        if os.name == "nt":
            finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
            root = subprocess.check_output([str(finder), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip()
            setup = Path(root) / "VC/Auxiliary/Build/vcvars64.bat"
            script = folder / "build.cmd"
            script.write_text(f'@call "{setup}" >nul\n@if errorlevel 1 exit /b 1\n@cl /nologo /std:c11 /O2 /LD "{source}" /link /OUT:"{binary}"\n')
            subprocess.run(["cmd.exe", "/d", "/c", str(script)], cwd=folder, check=True)
        else:
            subprocess.run([shutil.which("cc") or "cc", "-O3", "-shared", "-fPIC", str(source), "-lm", "-o", str(binary)], check=True)
    lib = ct.CDLL(str(binary))
    scan = lib.scan
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    scan.argtypes = [ct.c_int]*8 + [ptr]*5
    scan.restype = None
    return scan


def matched(packets, keys, ops, first=5):
    packets, keys = (np.ascontiguousarray(v, dtype=np.float64) for v in (packets, keys))
    paths, ticks, edges, m = packets.shape
    if m != 2 or keys.shape != (*packets.shape, 2):
        raise ValueError("Received report and key dimensions differ")
    result = np.zeros((paths, ticks, edges))
    for (width, startup), (blocks, ha) in ops.items():
        begin = max(first, width-1 if startup else 8)
        end = min(ticks, width if startup else ticks)
        if begin < end:
            kernel()(paths, ticks, edges, width, blocks.shape[2], begin, end, int(startup),
                     packets, keys, blocks, ha, result)
    return result


def mv(a,x): return (a@x[...,None])[...,0]


def design(e,c,m):
    # c: N x 8 rotations ending at previous step, e: corresponding edge IDs.
    n=len(c); width=c.shape[1]
    B=W[e,:,width-m:].transpose(0,2,1,3)
    right=book[c[:,-m:]]@POW[e,:m]
    X=(B@right).sum(1)
    U,s,V=np.linalg.svd(X,full_matrices=False)
    bound=(np.linalg.norm(B,axis=(-2,-1))*np.linalg.norm(right,axis=(-2,-1))).sum(1)
    keep=(s>s[:,:1]*1e-10)&(s>1e-12*bound[:,None])
    inv=np.divide(1.,s,out=np.zeros_like(s),where=keep)
    pinv=(V.swapaxes(1,2)*inv[:,None,:])@U.swapaxes(1,2)
    return U,keep,pinv,s


def forecast(e,c,nextcode,window,m):
    U,keep,pinv,s=design(e,c,m)
    z=np.einsum("nrhi,nhi->nr",W[e],window)
    project=mv(U.swapaxes(-1,-2),z)*keep
    score=(project**2).sum(1)
    L=book[nextcode]@POW[e,m]@pinv
    return score,mv(L,z),L@L.swapaxes(-1,-2),keep.sum(1),s[:,-1]**2


def scalar(mu,P,q,H,R,y,extra=0.):
    h=(q[...,None,:]@H)[...,0,:]
    ph=rec.mv(P,h)
    variance=(q*rec.mv(R,q)).sum(-1)+(ph*h).sum(-1)+extra
    residual=(q*y).sum(-1)-(h*mu).sum(-1)
    g=ph/variance[...,None]
    return (mu+g*residual[...,None],P-g[...,None]*ph[...,None,:],residual**2/variance)


def perpendicular(vector):
    norm=np.linalg.norm(vector,axis=-1)
    q=np.stack([-vector[...,1],vector[...,0]],axis=-1)
    q=np.divide(q,norm[...,None],out=np.zeros_like(q),where=norm[...,None]>0)
    q[...,0]=np.where(norm==0,1.,q[...,0])
    return q,norm


def setup(x):
    phy=x["phy"];end=x["end"];prot=x["protect"]
    masks=rec.screen.masks(prot)
    total=np.einsum("ij,btjd->btid",model.adjacency[nodes],phy.y[:,:end])
    for e,n in enumerate(node_index):
        total[:,:,n]+=x["disp"][:,:,e]-prot[:,:,e,None]*x["packets"][:,:,e]
    mi=masks[:,:,None]
    force=rec.mv(model.K_lookup[mi,nodes],phy.y[:,:end,nodes])+rec.mv(model.G_lookup[mi,nodes],total)
    return masks,force


def run(x,r,rho,base,remove_scalar_leak=False,return_state=False):
    masks,force=base
    end=x["end"];start=x["start"]
    shape=force.shape[:2]
    post=np.zeros_like(force[:,0]);loss=np.empty((shape[0],end-start,5))
    active=x["trigger"] & x["valid"] & (x["m"]>=2) & (x["rho"]<=rho)
    if r=="B0":active=np.zeros_like(active)
    if r=="Oracle":
        q,_=perpendicular(x["disp"])
    elif r.startswith("Fixed"):
        q=np.zeros_like(x["bhat"]);q[...,0]=1
    else:
        q,norm=perpendicular(x["bhat"]); active=active & (norm>0)
    extra=(q*rec.mv(x["cov"],q)).sum(-1) if r in ["FixedVar","FixedGuard","OnlineVar","OnlineGuard"] else np.zeros_like(active,dtype=float)
    counts=np.zeros_like(active)
    states=[]
    for k in range(1,end):
        mk=masks[:,k,None]
        post=rec.mv(model.F_lookup[mk,nodes],post)+force[:,k]
        if active[:,k].any():
            P=drop_cov[mk,nodes].copy()
            for ee in layers:
                p,idx=np.nonzero(active[:,k,ee]);e=ee[idx];n=node_index[e]
                if not len(p):continue
                payload=x["packets"][p,k,e]
                if remove_scalar_leak:
                    # Offline attribution: same observed gates, axes and gains; remove only
                    # the contamination in the recovered scalar channel.
                    payload=x["phy"].y[p,k,senders[e]]
                nxt,cov,z=scalar(post[p,n],P[p,n],q[p,k,e],model.H[senders[e]],rec.R[e],
                                 payload,extra[p,k,e])
                use=(z<=3.841) if r in ["OnlineGuard","FixedGuard"] else np.ones(len(z),bool)
                post[p[use],n[use]]=nxt[use];P[p[use],n[use]]=cov[use];counts[p[use],k,e[use]]=True
        if k>=start:
            loss[:,k-start]=np.square(post-x["phy"].x[:,k,None]).sum(-1)
            if return_state:states.append(post.copy())
    # Count nonhealthy episodes only in the twelve evaluation updates. For healthy
    # paths count activations over the whole record, independently of the MSE window.
    if not x["health"]:
        counts=counts.copy(); counts[:,:start]=False
        active=active.copy(); active[:,:start]=False
    truth=x["disp"];mag=np.linalg.norm(truth,axis=-1)
    leak=np.abs((q*truth).sum(-1));good=counts & (mag>0)
    sine=np.divide(leak,mag,out=np.zeros_like(leak),where=mag>0)
    stats=np.stack([counts.sum((1,2)),good.sum((1,2)),(sine*good).sum((1,2)),
                  (leak*good).sum((1,2)),(leak**2*good).sum((1,2)),(extra*good).sum((1,2)),
                  active.sum((1,2))],axis=-1)
    if return_state:return loss,stats,np.stack(states,axis=1)
    return loss,stats

with np.load(HERE / "frozen_arrays.npz", allow_pickle=False) as data:
    model = SimpleNamespace(**{k: data[k] for k in ("A","H","adjacency","K_lookup","G_lookup","F_lookup")}, T=150)
    ops = {(w, bool(s)): (data[f"blocks_{w}_{s}"], data[f"ha_{w}_{s}"]) for w,s in ((6,1),(7,1),(8,1),(8,0))}
    D, W, book, POW, nodes, receivers, senders, node_index, drop_cov, policy, initial, Q, R = (
        data[k] for k in ("D","W","book","POW","nodes","receivers","senders","node_index","drop_cov","policy","initial","Q","R"))
layers = [np.array([group[j] for group in [np.flatnonzero(node_index == i) for i in range(len(nodes))] if j < len(group)])
          for j in range(max(np.bincount(node_index)))]
def masks(protect):
    return (protect * (1 << np.arange(6))).sum(-1)
rec = SimpleNamespace(mv=mv, R=R, screen=SimpleNamespace(masks=masks))
