"""Read the publisher's plain Torch tensor ZIPs without importing or executing Torch pickle globals."""
import argparse, hashlib, io, json, pickle, zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath
import numpy as np
class TensorReader(pickle.Unpickler):
    def __init__(self,src,buffers,ziproot,endian):
        super().__init__(src)
        self.buffers,self.ziproot,self.endian=buffers,ziproot,endian
    def find_class(self,module,name):
        if (module,name)==('collections','OrderedDict'):return OrderedDict
        if (module,name) in [('torch._utils','_rebuild_tensor_v2'),('torch._utils','_rebuild_tensor')]:return self.rebuild
        if module=='torch':
            dtype={'FloatStorage':'f4','DoubleStorage':'f8','HalfStorage':'f2','LongStorage':'i8'}.get(name)
            if dtype:return dtype
        raise pickle.UnpicklingError(f'Unsupported global: {module}.{name}')
    def persistent_load(self,pid):
        if not isinstance(pid,tuple) or len(pid)!=5 or pid[0]!='storage':
            raise pickle.UnpicklingError('Unsupported storage')
        _,dtype,key,location,count=pid
        if dtype not in ('f4','f8','f2','i8') or not isinstance(key,str) or not key.isdecimal() or location!='cpu' or type(count) is not int or count<1:raise ValueError(pid)
        typ=np.dtype(self.endian+dtype)
        name=f'{self.ziproot}data/{key}'
        info=self.buffers.getinfo(name)
        if info.file_size!=count*typ.itemsize or info.file_size>160_000_000:raise ValueError('Storage length mismatch or oversized')
        return (self.buffers.read(name),typ)
    @staticmethod
    def rebuild(storage,offset,shape,strides,*ignored):
        data,typ=storage
        if type(offset) is not int or offset<0 or not 0<=len(shape)<=3 or len(shape)!=len(strides) or not all(type(n) is int and n>0 for n in shape) or not all(type(n) is int and n>=0 for n in strides): raise ValueError('Invalid shape or strides')
        if typ.itemsize*(offset+1+sum((n-1)*s for n,s in zip(shape,strides)))>len(data):raise ValueError('Out-of-range tensor')
        return np.ndarray(shape,typ,buffer=data,offset=offset*typ.itemsize,strides=tuple(n*typ.itemsize for n in strides))
def read_tensor(c,name):
    info=c.getinfo(name)
    if info.file_size>180_000_000: raise ValueError('Oversized tensor container')
    with zipfile.ZipFile(io.BytesIO(c.read(name))) as z:
        p,=[i for i in z.namelist() if i.endswith('/data.pkl')]
        root=p[:-len('data.pkl')]
        endian={'little':'<','big':'>'}[z.read(root+'byteorder').decode()] if root+'byteorder' in z.namelist() else '<'
        if z.getinfo(p).file_size>16384:raise ValueError('Oversized tensor metadata')
        return TensorReader(io.BytesIO(z.read(p)),z,root,endian).load()
