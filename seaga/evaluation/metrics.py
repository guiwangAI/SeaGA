"""Full-reference quality metrics, with normalized VGG LPIPS as the main perceptual score."""

from utils.loss_utils import ssim

keys = ['PSNR', 'SSIM', 'VGG_normalized', 'Alex_normalized', 'VGG_legacy']


def scores(x, y, lp, alex):
    mse = (x - y).square().mean()
    return [float(-10 * mse.log10()), float(ssim(x, y)),
            float(lp(x[None] * 2 - 1, y[None] * 2 - 1).mean()),
            float(alex(x[None] * 2 - 1, y[None] * 2 - 1).mean()),
            float(lp(x[None], y[None]).mean())]
