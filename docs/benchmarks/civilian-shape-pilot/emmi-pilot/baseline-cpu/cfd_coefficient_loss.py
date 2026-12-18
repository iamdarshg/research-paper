"""Shared primitive for exact-reference civilian CFD coefficient supervision."""
import math
import re
import torch
from torch.nn import functional as F

PUBLISHER_ALLOWLIST=frozenset({
    'https://huggingface.co/datasets/mistralai/Emmi-Wing',
    'https://huggingface.co/datasets/nvidia/HiLiftAeroML',
})
HASH=re.compile(r'[0-9a-f]{64}')

def _identity_ok(sample,label):
    # The dataloader supplies manifests previously checked against the source archive.
    # For a generated/grafted shape, the original wing geometry hash is not its hash.
    if not isinstance(sample,dict) or not isinstance(label,dict):return False
    if sample.get('publisher_split')!='train' or label.get('publisher_split')!='train':return False
    if not label.get('archive_and_geometry_verified') is True:return False
    if sample.get('publisher') not in PUBLISHER_ALLOWLIST:return False
    if not isinstance(sample.get('geometry_sha256'),str) or not HASH.fullmatch(sample['geometry_sha256']):return False
    if not isinstance(label.get('source_archive_sha256'),str) or not HASH.fullmatch(label['source_archive_sha256']):return False
    keys=('publisher','case','geometry_sha256','condition')
    if not all(k in sample and k in label and sample[k]==label[k] for k in keys):return False
    return sample['case'] is not None and isinstance(sample['condition'],dict) and bool(sample['condition'])

def add_cfd_coefficient_loss(geometry_loss, prediction=None, identities=None, labels=None,
                             *, weight=0., coefficient_scales=(1.,.1)):
    """Smooth L1 for CL/CD on verified training rows; preserve geometry-only runs."""
    if not math.isfinite(float(weight)) or weight<0:raise ValueError('invalid coefficient weight')
    if weight==0 or prediction is None or labels is None:
        return geometry_loss, {'coefficient_rows':0}
    if identities is None or len(identities)!=len(labels) or prediction.shape!=(len(labels),2):
        raise ValueError('expected matched identity/label records and an [N,2] CL/CD head')
    picks=[]; targets=[]
    for i,(identity,label) in enumerate(zip(identities,labels)):
        if not _identity_ok(identity,label):continue
        try: vals=(float(label['CL']),float(label['CD']))
        except (KeyError,ValueError,TypeError):continue
        if all(map(math.isfinite,vals)):
            picks.append(i);targets.append(vals)
    if not picks:return geometry_loss, {'coefficient_rows':0}
    scale=prediction.new_tensor(coefficient_scales)
    if tuple(scale.shape)!=(2,) or not torch.isfinite(scale).all() or (scale<=0).any():
        raise ValueError('coefficient scales must be positive finite CL/CD values')
    coeff=F.smooth_l1_loss(prediction[picks]/scale,prediction.new_tensor(targets)/scale)
    return geometry_loss+weight*coeff,{'coefficient_rows':len(picks),'coefficient_loss':coeff.detach()}

def positive_lift_drag_ratio(prediction,threshold=1e-6):
    """Metric only. No extra loss or unstable division for nonpositive lift."""
    cl,cd=prediction.unbind(dim=-1)
    good=cl>threshold
    safe=torch.where(good,cl,torch.ones_like(cl))
    return torch.where(good,cd/safe,torch.full_like(cl,float('nan')))
