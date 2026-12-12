"""Frozen causal 50-node projection kernel and independent SVD reference."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from control_model import PUBLIC, operators


@lru_cache(None)
def kernel():
    source = PUBLIC / 'platform_sources/7e4dda8c4f21_projection.c'
    content = source.read_bytes().replace(b'\r\n', b'\n')
    digest = hashlib.sha256(content).hexdigest()
    assert digest.startswith('7e4dda8c4f21')
    folder = Path(tempfile.gettempdir()) / ('paper1_projection_' + digest[:16])
    folder.mkdir(exist_ok=True)
    binary = folder / ('projection.dll' if os.name == 'nt' else 'projection.so')
    if not binary.exists():
        if os.name == 'nt':
            finder = Path(os.environ['ProgramFiles(x86)']) / 'Microsoft Visual Studio/Installer/vswhere.exe'
            home = subprocess.check_output([str(finder), '-latest', '-products', '*', '-requires',
                                            'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                                            '-property', 'installationPath'], text=True).strip()
            setup = Path(home) / 'VC/Auxiliary/Build/vcvars64.bat'
            script = folder / 'build.cmd'
            script.write_text(f'@call "{setup}" >nul\n@if errorlevel 1 exit /b 1\n@cl /nologo /std:c11 /O2 /LD /Tc"{source}" /link /OUT:"{binary}"\n')
            subprocess.run(['cmd.exe','/d','/c',str(script)], cwd=folder, check=True)
        else:
            subprocess.run(['cc','-O3','-shared','-fPIC',str(source),'-lm','-o',str(binary)], check=True)
    function = ct.CDLL(str(binary)).scan
    function.argtypes = [ct.c_int]*8 + [np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')]*5
    function.restype = None
    return function


def scan(packets, keys, width=8, mode='matched'):
    packets = np.ascontiguousarray(packets)
    keys = np.ascontiguousarray(keys)
    paths, ticks, edges, _ = packets.shape
    assert keys.shape == (*packets.shape, 2)
    result = np.zeros(packets.shape[:-1])
    if width <= 8 and mode == 'matched':
        for (w, s), (blocks, ha) in operators(width).items():
            begin, end = (w-1,w) if s else (max(5,w),ticks)
            if begin < end <= ticks:
                kernel()(paths,ticks,edges,w,blocks.shape[2],begin,end,s,packets,keys,blocks,ha,result)
        return result
    if mode == 'both' and width <= 8:
        flipped = keys * np.where(np.arange(ticks)%2, -1, 1)[None,:,None,None,None]
        return np.maximum(scan(packets, keys, width), scan(packets, flipped, width))
    if mode == 'energy':
        for (w,s),(blocks,_) in operators(width).items():
            begin,end=(w-1,w) if s else (max(5,w),ticks)
            if begin>=end:
                continue
            windows=np.lib.stride_tricks.sliding_window_view(packets,w,axis=1).transpose(0,1,4,2,3)
            windows=windows[:,begin-w+1:end-w+1,s:]
            white=np.einsum('btwem,ewrm->bter',windows,blocks[:,s:],optimize=True)
            result[:,begin:end]=np.square(white).sum(-1)
        return result
    for t in range(5,ticks):
        w, s = min(width,t+1), int(t<width)
        blocks, ha = operators(width)[w,s]
        lo = t-w+1
        result[:,t] = window_score(packets[:,lo:t+1], keys[:,lo:t+1], blocks, ha, s, mode)
    return result


def window_score(packets, keys, blocks, ha, startup=0, mode='matched'):
    """Direct rank-truncated SVD for arbitrary state/output dimensions."""
    blocks = blocks[:,startup:]
    ha = ha[:,startup:]
    packets = packets[:,startup:]
    keys = keys[:,startup:]
    z = np.einsum('ewrm,bwem->ber',blocks,packets)
    if mode == 'energy':
        return np.square(z).sum(-1)
    rms = np.linalg.norm(blocks, axis=(-2,-1))
    result = np.zeros(z.shape[:-1])
    for sign in ((1,-1) if mode=='both' else (1,)):
        model = keys @ ha.transpose(1,0,2,3)
        model = model * (sign**np.arange(len(ha[0])))[None,:,None,None,None]
        terms = blocks[None] @ model.transpose(0,2,1,3,4)
        cumulative = np.cumsum(terms[:,:,::-1],axis=2)
        size = np.cumsum((rms[None]*np.linalg.norm(model,axis=(-2,-1)).transpose(0,2,1))[:,:,::-1],axis=2)
        u, s, _ = np.linalg.svd(cumulative, full_matrices=False)
        keep = s > np.maximum(s[..., :1]*1e-10, 1e-12*size[...,None])
        projection = np.einsum('bewri,ber->bewi',u,z)
        result = np.maximum(result,(np.square(projection)*keep).sum(-1).max(-1))
    return result
