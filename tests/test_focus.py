"""Focus stacks of a known subject: the merged picture has to be sharper than any single shot."""
import cv2
import numpy as np
import pytest
from samples import town_map

from overlapse.focus import merge_focus

RIM = 40


@pytest.fixture(scope="module")
def subject():
    return town_map()[600:1680, 800:2720]


def take_stack(subject, folder, count=5):
    """The subject slopes away from left to right. Each shot is sharp in one strip, and a little larger, shifted,
    brighter and noisier than the last one."""
    height, width = subject.shape[:2]
    random = np.random.default_rng(3)
    blurs = [subject.astype(np.float32)]
    blurs += [cv2.GaussianBlur(blurs[0], (0, 0), 1.5 * k) for k in range(1, count)]
    depth = np.linspace(-.5, count - .5, width)
    paths, shots = [], []
    for number in range(count):
        off = np.abs(depth - number).clip(0, count - 1.001)
        low, part = off.astype(int), (off % 1)[None, :, None]
        columns = np.arange(width)
        stack = np.stack(blurs)
        shot = stack[low, :, columns].transpose(1, 0, 2) * (1 - part) + stack[low + 1, :, columns].transpose(1, 0, 2) * part
        away = number - count // 2
        move = cv2.getRotationMatrix2D((width / 2, height / 2), .05 * away, 1 + .006 * away)
        move[:, 2] += 4 * away, -3 * away
        shot = cv2.warpAffine(shot, move, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        shot = np.clip(shot * (1 + .02 * away) + random.normal(0, 2, shot.shape), 0, 255).astype(np.uint8)
        paths.append(folder / f"{number}.png")
        shots.append(shot)
        cv2.imwrite(str(paths[-1]), shot)
    return paths, shots


def error(picture, truth):
    inside = np.s_[RIM:-RIM, RIM:-RIM]
    return np.abs(picture[inside].astype(float) - truth[inside]).mean()


def test_merged_stack_is_sharp_all_over(subject, tmp_path):
    paths, shots = take_stack(subject, tmp_path)
    merged = merge_focus(paths)
    assert merged.shape == subject.shape
    middle = shots[len(shots) // 2]                     # the only one that lines up with the subject
    assert error(merged, subject) < .5 * error(middle, subject)
    for strip in np.array_split(np.arange(RIM, subject.shape[1] - RIM), 5):
        detail = [cv2.Laplacian(cv2.GaussianBlur(p, (0, 0), 1), cv2.CV_32F)[RIM:-RIM, strip].std()
                  for p in (merged, subject)]
        assert detail[0] > .8 * detail[1]


def test_shots_of_different_places_are_refused(tmp_path):
    whole = town_map()
    for number, left in enumerate((0, 1700)):
        cv2.imwrite(str(tmp_path / f"{number}.png"), whole[:1080, left:left + 1900])
    with pytest.raises(ValueError, match="do not line up"):
        merge_focus(sorted(tmp_path.iterdir()))


def test_one_shot_is_no_stack(tmp_path):
    with pytest.raises(ValueError, match="at least two"):
        merge_focus([tmp_path / "0.png"])
