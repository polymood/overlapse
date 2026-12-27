"""From photos to camera positions.

    frames       photos shrunk to working size
    background   telling the table from the object
    features     distinctive details in every photo
    matching     candidate ways two photos can fit together
    layout       one arrangement that makes all the fits agree
    cameras      the two camera models: flat subject, or scenery
    solve_*      exact camera positions

Working-size pixels are the unit everywhere, also for distances on the subject.
"""
