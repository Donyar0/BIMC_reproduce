"""Forward-only visual-to-text calibration with real visual means."""
import torch
import torch.nn.functional as F
from .fm import DeepFlowMatchingNet
from .s1_flow import unit


def real_means(cache):
    features = unit(cache['image_features']).cpu()
    labels = cache['image_labels'].cpu()
    return unit(torch.stack([features[labels == c].mean(0) for c in cache['class_ids']]))


def load_model(checkpoint, device):
    model = DeepFlowMatchingNet(**checkpoint['architecture']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.flow_direction = checkpoint.get('direction', 'text_to_visual')
    return model


@torch.no_grad()
def build_bank(checkpoint, memory, *, previous_bank=None):
    """Append real visual means and text prototypes without evaluating Flow."""
    if memory['encoder_id'] != checkpoint['encoder_id']:
        raise ValueError('Encoder mismatch')
    ids = list(memory['class_ids'])
    current = dict(class_ids=ids, text=memory['text'].cpu().clone(),
                   real=memory['real'].cpu().clone(), encoder_id=checkpoint['encoder_id'])
    if previous_bank is None:
        return current
    if previous_bank['encoder_id'] != checkpoint['encoder_id']:
        raise ValueError('Encoder mismatch')
    if set(previous_bank['class_ids']) & set(ids):
        raise ValueError('Current classes must not overlap previous bank')
    return dict(class_ids=list(previous_bank['class_ids']) + ids,
                text=torch.cat([previous_bank['text'], current['text']]),
                real=torch.cat([previous_bank['real'], current['real']]),
                encoder_id=checkpoint['encoder_id'])


@torch.no_grad()
def classify_forward(model, image_features, bank, *, alpha, gamma):
    """Raw visual means and forward visual-to-text calibration only."""
    if not 0 <= alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError('alpha and gamma must be in [0, 1]')
    if getattr(model, 'flow_direction', None) != 'visual_to_text':
        raise ValueError('Forward classifier requires visual_to_text checkpoint')
    z = unit(image_features)
    if gamma == 1:
        scores = z @ bank['real'].to(z.device).T
    else:
        calibrated = z
        if alpha != 0:
            t = torch.zeros((len(z), 1), device=z.device)
            calibrated = F.normalize(z + alpha*model(z, t), dim=-1)
        semantic = calibrated @ bank['text'].to(z.device).T
        scores = semantic if gamma == 0 else gamma*(z @ bank['real'].to(z.device).T)+(1-gamma)*semantic
    ids = torch.tensor(bank['class_ids'], device=z.device)
    return ids[scores.argmax(-1)], scores
