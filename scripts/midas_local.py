"""Load MiDaS v2.1 small from a local clone of the official repository and local weights."""
import sys, torch
EXT = '/home/claude/ext'
sys.path.append(f'{EXT}/MiDaS')
import midas.blocks as mb
_hub_load = torch.hub.load
def _local_effnet(repo, name, pretrained=False, exportable=False):
    return _hub_load(f'{EXT}/gen-efficientnet-pytorch', name, source='local', pretrained=False, exportable=exportable)
mb.torch.hub.load = _local_effnet
from midas.midas_net_custom import MidasNet_small

def load_midas(weights='/home/claude/weights/midas_v21_small_256.pt'):
    m = MidasNet_small(None, features=64, backbone='efficientnet_lite3', exportable=True, non_negative=True, blocks={'expand': True})
    sd = torch.load(weights, map_location='cpu', weights_only=True)
    msg = m.load_state_dict(sd)
    m.eval()
    return m, msg
