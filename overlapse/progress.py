"""Progress reporting. A reporter is any function taking (fraction done, message); raising in it stops the work."""


def silent(fraction, message=""):
    """Reporter for when nobody is watching."""


def portion(report, start, share, message=None):
    """Reporter for a sub-task that covers `share` of the whole, from `start` on."""
    return lambda fraction, text="": report(start + share * fraction, message or text)
