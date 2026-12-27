"""Where one photo hands over to the next: along lines where both agree, around tall parts and not through them.

Every pair of overlapping photos is cut along the cheapest line (graph cut), at half the working size.
"""
import cv2
import numpy as np

SHRINK = 2
SMALLEST_SHARE = .004       # photos with less than this at a spot are out of the running
KEEP_WHOLE_COST = 3


def place_seams(plan, matched, keep_whole, pool):
    """Fills in `weight` of all pieces. matched: the photos with matched light, by photo number."""
    forbidden = np.zeros((plan.height, plan.width), np.float32)
    for left, right, top, bottom in keep_whole:
        forbidden[int(top * plan.height):int(np.ceil(bottom * plan.height)),
                  int(left * plan.width):int(np.ceil(right * plan.width))] = KEEP_WHOLE_COST
    overlaps = plan.overlaps()
    costs = list(pool.map(lambda o: _cost(plan, matched, forbidden, o), overlaps))

    masks = {i: ((piece.share > SMALLEST_SHARE) * 255).astype(np.uint8)[::SHRINK, ::SHRINK]
             for i, piece in plan.pieces.items()}
    finder = cv2.detail_GraphCutSeamFinder("COST_COLOR")
    for overlap, cost in zip(overlaps, costs):
        _cut(plan, masks, overlap, cost, finder)
    _one_photo_per_pixel(plan, masks)
    _blend_weights(plan, masks)


def _cost(plan, matched, forbidden, overlap):
    """Cost of running the seam through each pixel, at the shrunk size."""
    first, second = matched[overlap.first][overlap.first_area], matched[overlap.second][overlap.second_area]
    difference = abs(first - second).sum(2)
    # Large differences are tall parts seen from two sides: keep a distance from them too
    cost = cv2.GaussianBlur(difference, (0, 0), 1.5) + 2 * cv2.GaussianBlur(np.maximum(difference - .12, 0), (0, 0), 9)
    cost = cost + .3 * abs(cv2.Laplacian(first[..., 1], cv2.CV_32F)) + .004
    height, width = cost.shape
    cost += forbidden[overlap.y:overlap.y + height, overlap.x:overlap.x + width]
    first_share = plan.pieces[overlap.first].share[overlap.first_area]
    second_share = plan.pieces[overlap.second].share[overlap.second_area]
    cost += .02 * ((first_share - second_share) / np.maximum(first_share + second_share, 1e-3)) ** 2
    return cv2.resize(cost, None, fx=1 / SHRINK, fy=1 / SHRINK, interpolation=cv2.INTER_AREA)


def _cut(plan, masks, overlap, cost, finder):
    """Divide one overlap between its two photos, in their masks."""
    first_mask = masks[overlap.first][_shrunk_area(overlap.first_area, cost.shape)]
    second_mask = masks[overlap.second][_shrunk_area(overlap.second_area, cost.shape)]
    height, width = np.minimum(first_mask.shape, second_mask.shape)
    crop = np.s_[:height, :width]
    first_mask, second_mask, cost = first_mask[crop], second_mask[crop], cost[crop]        # views: writing changes masks
    both = (first_mask > 0) & (second_mask > 0)
    if not both.any():
        return

    # At the ends of the fading band ownership decides, so mark those pixels as belonging to one photo only
    first_share = plan.pieces[overlap.first].share[overlap.first_area][::SHRINK, ::SHRINK][crop]
    second_share = plan.pieces[overlap.second].share[overlap.second_area][::SHRINK, ::SHRINK][crop]
    first_part = first_share / np.maximum(first_share + second_share, 1e-4)
    first_try, second_try = first_mask.copy(), second_mask.copy()
    second_try[(first_part > .97) & (first_mask > 0)] = 0
    first_try[(first_part < .03) & (second_try > 0)] = 0

    # The finder squares differences between two images: give it the root of the cost and plain zeros.
    # The factor makes the cost large against the finder's built-in constant of 1.
    as_image = np.zeros((height, width, 3), np.float32)
    as_image[..., 0] = np.sqrt(cost * 400)
    images = [cv2.UMat(as_image), cv2.UMat(np.zeros_like(as_image))]
    result = finder.find(images, [(0, 0), (0, 0)], [cv2.UMat(first_try), cv2.UMat(second_try)])
    first_keeps, second_keeps = (m.get() if isinstance(m, cv2.UMat) else m for m in result)
    first_mask[both & (first_keeps == 0) & (second_keeps > 0)] = 0
    second_mask[both & (second_keeps == 0) & (first_keeps > 0)] = 0


def _shrunk_area(area, shape):
    top, left = ((side.start + 1) // SHRINK for side in area)
    return np.s_[top:top + shape[0], left:left + shape[1]]


def _one_photo_per_pixel(plan, masks):
    """Settle places where three photos met or an overlap was too small to cut."""
    shape = (plan.height + SHRINK - 1) // SHRINK, (plan.width + SHRINK - 1) // SHRINK
    best, winner = np.zeros(shape, np.float32), np.full(shape, -1, np.int16)
    for i, piece in plan.pieces.items():
        area = _shrunk_area(piece.area, masks[i].shape)
        value = piece.share[::SHRINK, ::SHRINK] + (masks[i] > 0)        # seam winners first, ownership fills holes
        value = value[:best[area].shape[0], :best[area].shape[1]]
        wins = (value > best[area]) & (value > SMALLEST_SHARE)
        best[area][wins], winner[area][wins] = value[wins], i
    for i, piece in plan.pieces.items():
        own = winner[_shrunk_area(piece.area, masks[i].shape)] == i
        masks[i][:] = 0
        masks[i][:own.shape[0], :own.shape[1]][own] = 255


def _blend_weights(plan, masks):
    """Full-size weights from the masks, soft over a few pixels."""
    total = np.zeros((plan.height, plan.width), np.float32)
    for i, piece in plan.pieces.items():
        mask = cv2.resize(masks[i].astype(np.float32) / 255, piece.share.shape[::-1], interpolation=cv2.INTER_LINEAR)
        piece.weight = cv2.GaussianBlur(mask, (0, 0), 1.2) * (piece.share > 0)
        total[piece.area] += piece.weight
    for piece in plan.pieces.values():                      # nothing may stay empty: fall back to plain ownership
        piece.weight = np.where(total[piece.area] < .05, piece.share, piece.weight)
