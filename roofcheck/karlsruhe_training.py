"""Read Karlsruhe V3/V4/V5 training pairs without losing the 255 ignore label.

The single-flight dataset is synthetic training data, not a real validation set.
Crops are generated on demand; never split crops or variants of one flight.
"""
from pathlib import Path
import hashlib
import json
import zipfile

import cv2
import numpy as np


def iter_pairs(run, *, crops=True):
    """Yield RGB uint8, mask uint8, metadata from a completed V3, V4 or V5 run directory.

    The mask values are 0 (bare roof), 1 (snow), 255 (ignored).
    Configure the segmentation loss with ignore_index=255.
    """
    run = Path(run)
    info = json.loads((run / 'dataset.json').read_text())
    if info.get('config', {}).get('version') not in (3, 4, 5):
        raise ValueError('Expected Karlsruhe V3, V4 or V5 dataset')
    if info.get('config', {}).get('texture', {}).get('diagnostic', False):
        raise ValueError('Diagnostic texture datasets are not training data')
    rows = [json.loads(line) for line in (run / 'manifest.jsonl').read_text().splitlines() if line]
    if len(rows) != info['count'] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Invalid manifest count or duplicate sample ID')
    by_shard = {}
    for row in rows:
        if row.get('split') != 'train_only' or not row.get('geographic_group'):
            raise ValueError('Missing synthetic training-only grouping')
        by_shard.setdefault(row['shard'], []).append(row)
    receipts = {s['zip']: s for s in info['shards']}
    if set(receipts) != set(by_shard):
        raise ValueError('Shard manifest mismatch')
    for shard, group in by_shard.items():
        if Path(shard).name != shard or shard in {'.', '..'}:
            raise ValueError('Unsafe shard path')
        with (run / shard).open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        if digest != receipts[shard]['sha256'] or len(group) != receipts[shard]['count']:
            raise ValueError(f'Shard integrity failure: {shard}')
        with zipfile.ZipFile(run / shard) as z:
            support = cv2.imdecode(np.frombuffer(z.read('roof_support.png'), np.uint8), cv2.IMREAD_GRAYSCALE)
            for row in group:
                image = cv2.imdecode(np.frombuffer(z.read(row['image']), np.uint8), cv2.IMREAD_COLOR)
                mask = cv2.imdecode(np.frombuffer(z.read(row['mask']), np.uint8), cv2.IMREAD_UNCHANGED)
                if image is None or mask is None or support is None or mask.ndim != 2 or mask.dtype != np.uint8:
                    raise ValueError(f'Invalid pair: {row["id"]}')
                if image.shape[:2] != mask.shape or support.shape != mask.shape or not set(np.unique(mask)) <= {0, 1, 255}:
                    raise ValueError(f'Misaligned or invalid labels: {row["id"]}')
                if np.any(mask[support == 0] != 255):
                    raise ValueError(f'Labels outside support: {row["id"]}')
                counts = {str(k): int(np.count_nonzero(mask == k)) for k in (0, 1, 255)}
                if counts != row['pixel_counts']:
                    raise ValueError(f'Pixel counts mismatch: {row["id"]}')
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                h, w = mask.shape
                boxes = row['crop_boxes_xyxy'] if crops else [[0, 0, w, h]]
                for box in boxes:
                    x0, y0, x1, y1 = box
                    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                        raise ValueError(f'Invalid crop: {row["id"]}')
                    y = mask[y0:y1, x0:x1]
                    if np.any(y != 255):
                        yield rgb[y0:y1, x0:x1].copy(), y.copy(), dict(row, crop_xyxy=box)
