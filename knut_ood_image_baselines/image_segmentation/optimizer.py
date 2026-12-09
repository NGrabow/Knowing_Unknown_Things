"""
Snapshot restoring, adapted from https://github.com/NVIDIA/semantic-segmentation
(via https://github.com/SegmentMeIfYouCan/road-anomaly-benchmark)
"""
import torch


def restore_snapshot(net, snapshot, device=None):
    """
    Restore weights from a snapshot file, tolerating missing/mismatched keys.
    """
    checkpoint = torch.load(snapshot, map_location=device or "cpu")
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    return forgiving_state_restore(net, state_dict)


def forgiving_state_restore(net, loaded_dict):
    """
    Handle partial loading when some tensors don't match up in size.
    Because we want to use models that were trained off a different
    number of classes.
    """
    net_state_dict = net.state_dict()
    new_loaded_dict = {}
    for k in net_state_dict:
        if k in loaded_dict and net_state_dict[k].size() == loaded_dict[k].size():
            new_loaded_dict[k] = loaded_dict[k]
    net_state_dict.update(new_loaded_dict)
    net.load_state_dict(net_state_dict)
    return net
