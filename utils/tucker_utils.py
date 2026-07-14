from tensorly.decomposition import tucker, non_negative_tucker, non_negative_tucker_hals
import tensorly as tl
import torch
tl.set_backend("pytorch")

def tucker_decomp(tensor, rank, non_neg=False, normalize=False):
    ret_device = tensor.device
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.from_numpy(tensor)
    if tensor.device != "cuda":
        tensor = tensor.to("cuda")

    if non_neg:
        result = non_negative_tucker(
            tensor, 
            rank=rank
        )
    else:
        result = tucker(
            tensor, 
            rank=rank
        )

    if normalize:
        result.normalize()

    core = result.core
    factors = result.factors
    if core.device != ret_device:
        core = core.to(ret_device)
        factors = [factor.to(ret_device) for factor in factors]
    return core, factors

def recon_not_temporal(core, uh, uw, uc):
    return torch.einsum('tijk,hi,wj,ck->thwc', core, uh, uw, uc)


def recon_not_temporal_batch(core, uh, uw, uc):
    return torch.einsum('btjkl,bhj,bwk,bcl->bthwc', core, uh, uw, uc)

def recon_temporal_batch(cores, ut, uh, uw, uc):
    return torch.einsum('bijkl,bti,bhj,bwk,bcl->bthwc', cores, ut, uh, uw, uc)