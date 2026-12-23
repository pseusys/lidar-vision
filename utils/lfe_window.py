"""LFE's training with its loss inside a window of rays alone: Sixth-Sense's camera window, the only rays labelled, on
the whole 360-ray circle as input -- the way TAKHeLiPeD's memory and Sixth-Sense's own network train (decided 2026-12-19).

`lfe_upstream.py --window FIRST COUNT` copies this file into their `utils/` beside their own modules and rebinds, after
their script's own imports, the five names their two training scripts use to the forms `windowed` returns:

  - their generators, each target given the window's mask: a second channel beside the segmentation target, and a
    first channel before PPN's anchor grid, set on the anchors of the sectors the window covers whole;
  - PPN's loss, their own `loc_model_loss_with_mask`, which reads that first channel and is their `loc_model_loss` when
    every anchor is included;
  - the segmentation loss, their `mixed_loss` -- half Dice, half weighted cross-entropy -- over the window's rays alone,
    and the same number as theirs when every ray is kept. This is the one form written here, a stated departure:
    without it their loss would call every unlabelled person outside the camera background;
  - their metric adapter, each metric weighted by the mask.

Runs under `.venv-lfe` (TensorFlow 2.15), from their directory; nothing of this project is imported.
"""
import numpy as np
import tensorflow as tf

from .localization import LocDataGenerator as _LocDataGenerator
from .models import dice_loss, loc_model_loss_with_mask, weighted_ce_loss
from .models import logistic_adapter as _logistic_adapter
from .segmentation import SegDataGenerator as _SegDataGenerator


def ray_mask(loader, first: int, count: int) -> np.ndarray:
    """`[SCAN_WIDTH]`, 1 on rays `first` to `first + count`."""
    mask = np.zeros(loader.SCAN_WIDTH, np.float32)
    mask[first:first + count] = 1.0
    return mask


def anchor_mask(loader, first: int, count: int) -> np.ndarray:
    """`[NUM_SECTORS, NUM_ANCHORS_PER_SECTOR]`, 1 on every anchor of the sectors rays `first` to `first + count` cover
    whole. A window off the sector grid is refused: a sector half inside it would be half labelled."""
    rays = loader.SCAN_WIDTH // loader.NUM_SECTORS
    if first % rays or count % rays:
        raise ValueError(f"rays {first} to {first + count} do not lie on whole sectors of {rays} rays")
    mask = np.zeros((loader.NUM_SECTORS, loader.NUM_ANCHORS_PER_SECTOR), np.float32)
    mask[first // rays:(first + count) // rays] = 1.0
    return mask


def windowed(first: int, count: int):
    """`SegDataGenerator, LocDataGenerator, mixed_loss, loc_model_loss, logistic_adapter`, each keeping to rays `first`
    to `first + count`."""

    class SegDataGenerator(_SegDataGenerator):
        def __call__(self):
            mask = ray_mask(self.loader, first, count)[:, None]
            for scan, seg in super().__call__():
                yield scan, np.concatenate([seg, mask], axis=1)

        @staticmethod
        def from_loader(loader, **kwargs) -> tf.data.Dataset:
            g = SegDataGenerator(loader, **kwargs)
            return tf.data.Dataset.from_generator(g, output_signature=(
                tf.TensorSpec(shape=(loader.SCAN_WIDTH, 1), dtype=tf.float32),
                tf.TensorSpec(shape=(loader.SCAN_WIDTH, 2), dtype=tf.float32),
            )).apply(tf.data.experimental.assert_cardinality(len(g)))

    class LocDataGenerator(_LocDataGenerator):
        def __call__(self):
            mask = anchor_mask(self.loader, first, count)[:, :, None]
            for scan, grid in super().__call__():
                yield scan, np.concatenate([mask, grid], axis=2)

        @staticmethod
        def from_loader(loader, **kwargs) -> tf.data.Dataset:
            g = LocDataGenerator(loader, **kwargs)
            return tf.data.Dataset.from_generator(g, output_signature=(
                tf.TensorSpec(shape=(loader.SCAN_WIDTH, 1), dtype=tf.float32),
                tf.TensorSpec(shape=(loader.NUM_SECTORS, loader.NUM_ANCHORS_PER_SECTOR, 4), dtype=tf.float32),
            )).apply(tf.data.experimental.assert_cardinality(len(g)))

    def mixed_loss(y_true, y_pred):
        """Their `mixed_loss` as Keras reduces it -- half the batch's mean Dice, half its mean weighted cross-entropy --
        on the window's rays alone."""
        seg, mask = y_true[..., :1], y_true[..., 1:]
        dice = dice_loss(seg * mask, tf.nn.sigmoid(y_pred) * mask)
        ce = tf.reduce_sum(weighted_ce_loss(seg, y_pred) * mask) / tf.reduce_sum(mask)
        return 0.5 * (tf.reduce_mean(dice) + ce)

    def logistic_adapter(clazz):
        base = _logistic_adapter(clazz)

        class Windowed(base):
            def update_state(self, y_true, y_pred, sample_weight=None):
                return super().update_state(y_true[..., :1], y_pred, sample_weight=y_true[..., 1:])

        return Windowed

    return SegDataGenerator, LocDataGenerator, mixed_loss, loc_model_loss_with_mask, logistic_adapter
