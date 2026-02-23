import numpy as np
import torch


class SequenceAugmentor(object):
    @staticmethod
    def _clone_as_numpy(arr):
        if torch.is_tensor(arr):
            return arr.detach().cpu().numpy().copy(), True, arr.dtype, arr.device
        return np.array(arr, copy=True), False, None, None

    @staticmethod
    def _restore(arr, as_tensor, dtype, device):
        if as_tensor:
            return torch.as_tensor(arr, dtype=dtype, device=device)
        return arr

    @staticmethod
    def item_crop(seq, seq_len, crop_rate):
        seq_np, as_tensor, dtype, device = SequenceAugmentor._clone_as_numpy(seq)
        cropped = np.zeros_like(seq_np)
        pos = np.zeros_like(seq_np)
        aug_len = []
        for i, length in enumerate(seq_len):
            length = int(length)
            if length <= 0:
                aug_len.append(0)
                continue
            keep = max(1, int(length * crop_rate))
            keep = min(keep, length)
            start = 0 if keep == length else np.random.randint(0, length - keep + 1)
            cropped[i, :keep] = seq_np[i, start:start + keep]
            pos[i, :keep] = np.arange(1, keep + 1)
            aug_len.append(keep)
        return (
            SequenceAugmentor._restore(cropped, as_tensor, dtype, device),
            SequenceAugmentor._restore(pos, as_tensor, dtype, device),
            np.array(aug_len, dtype=np.int_),
        )

    @staticmethod
    def item_reorder(seq, seq_len, reorder_rate):
        seq_np, as_tensor, dtype, device = SequenceAugmentor._clone_as_numpy(seq)
        reordered = np.array(seq_np, copy=True)
        for i, length in enumerate(seq_len):
            length = int(length)
            if length <= 1:
                continue
            reorder_len = max(2, int(length * reorder_rate))
            reorder_len = min(reorder_len, length)
            if reorder_len <= 1:
                continue
            start = 0 if reorder_len == length else np.random.randint(0, length - reorder_len + 1)
            segment = reordered[i, start:start + reorder_len].copy()
            np.random.shuffle(segment)
            reordered[i, start:start + reorder_len] = segment
        return SequenceAugmentor._restore(reordered, as_tensor, dtype, device)

    @staticmethod
    def item_mask(seq, seq_len, mask_rate, mask_idx):
        seq_np, as_tensor, dtype, device = SequenceAugmentor._clone_as_numpy(seq)
        masked = np.array(seq_np, copy=True)
        for i, length in enumerate(seq_len):
            length = int(length)
            if length <= 0:
                continue
            mask_num = max(1, int(length * mask_rate))
            mask_num = min(mask_num, length)
            indices = np.random.choice(length, size=mask_num, replace=False)
            masked[i, indices] = mask_idx
        return SequenceAugmentor._restore(masked, as_tensor, dtype, device)
